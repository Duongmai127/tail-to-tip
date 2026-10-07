"""
Evaluate a checkpoint: aggregate + per-sample metrics and qualitative figures
(random samples, best-k and worst-k by composite score).

    python scripts/evaluate.py --config outputs/exp1/config.yaml
    python scripts/evaluate.py --config my.yaml --checkpoint colab_best_model.pt --split val
    python scripts/evaluate.py --config outputs/exp1/config.yaml --diagnostics

Defaults: checkpoint = <output_dir>/best_model.pt, split = test,
          results   = <output_dir>/<split>_eval
Accepts both new checkpoints and bare state_dicts (as saved by the Colab notebook).
--diagnostics also prints heatmap peak confidence and tail/tip peak separation.
"""

from __future__ import annotations

import heapq
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure  # OO API: works headless, no pyplot state
from tqdm import tqdm

from curved_needle_tracking.config import Config, config_parser, resolve_device
from curved_needle_tracking.dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataset, build_loader
from curved_needle_tracking.metrics import (decode_heatmap, dice_score, eval_composite_score, keypoint_metrics,
                            keypoint_metrics_per_kp, per_sample_dice, per_sample_px_err)
from curved_needle_tracking.model import build_model, load_checkpoint


# ---- figures -------------------------------------------------------------------
def unnormalize(img_tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (img_tensor.cpu() * std + mean).clamp(0, 1)


def save_figure(record: dict, save_path, img_size: int, title_prefix: str = "") -> None:
    img_np = unnormalize(record["image"]).permute(1, 2, 0).numpy()
    pred_mask_np = record["pred_mask"][0].numpy()
    mask_gt_np = record["mask_gt"][0].numpy()
    coords, presence = record["coords"], record["presence"]
    kp_gt, kp_valid_gt = record["kp_gt"], record["kp_valid_gt"]

    fig = Figure(figsize=(18, 6))
    axes = fig.subplots(1, 3)

    # Panel 1: image + masks (pred red, GT green) + keypoints (GT o, pred x)
    axes[0].imshow(img_np)
    axes[0].imshow(pred_mask_np, alpha=0.35, cmap="Reds")
    axes[0].imshow(mask_gt_np, alpha=0.35, cmap="Greens")
    for k, name, color in [(0, "tail", "yellow"), (1, "tip", "cyan")]:
        if kp_valid_gt[k] > 0:
            x, y = kp_gt[2 * k].item() * img_size, kp_gt[2 * k + 1].item() * img_size
            axes[0].plot(x, y, "o", color=color, markersize=10, markeredgecolor="black", label=f"gt_{name}")
        if presence[k] > 0:
            axes[0].plot(coords[k, 0].item(), coords[k, 1].item(), "x", color=color,
                         markersize=10, markeredgewidth=3, label=f"pred_{name}")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title("overlay + keypoints")
    axes[1].imshow(mask_gt_np, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("GT mask")
    axes[2].imshow(pred_mask_np, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("pred mask")
    for ax in axes:
        ax.axis("off")

    px_err = record["mean_px_err"]
    px_str = f"{px_err:.1f}px" if not np.isnan(px_err) else "nan"
    fig.suptitle(f"{title_prefix}{Path(record['frame_path']).name} | dice={record['dice']:.3f} | px_err={px_str}",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))  # leave room for the suptitle
    fig.savefig(save_path, bbox_inches="tight", dpi=120)


# ---- evaluation ----------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, output_dir, device, img_size: int = 512, presence_thresh: float = 0.5,
             px_err_target: float = 10.0, n_qualitative: int = 20, n_best_worst: int = 10) -> dict:
    model.eval()
    output_dir = Path(output_dir)
    for sub in ("random", "best", "worst"):
        (output_dir / "qualitative" / sub).mkdir(parents=True, exist_ok=True)

    sample_rows, batch_metrics = [], []
    # Bounded heaps keep only the current best/worst k samples' tensors in memory
    best_heap, worst_heap = [], []   # entries: (key, tiebreak, record)
    tiebreak = itertools.count()
    random_saved = 0

    for batch in tqdm(loader, desc="evaluate"):
        image = batch["image"].to(device)
        mask_gt = batch["mask"].to(device)
        kp_gt = batch["keypoints"].to(device)
        kp_valid_gt = batch["kp_valid"].to(device)

        mask_logits, heatmap_logits = model(image)
        pred_mask = (torch.sigmoid(mask_logits) > 0.5).float()
        coords, presence, _ = decode_heatmap(heatmap_logits, presence_thresh)

        batch_metrics.append({
            "dice": dice_score(mask_logits, mask_gt),
            **keypoint_metrics(heatmap_logits, kp_gt, kp_valid_gt, img_size, presence_thresh),
            **keypoint_metrics_per_kp(heatmap_logits, kp_gt, kp_valid_gt, img_size, presence_thresh),
        })

        for i in range(image.shape[0]):
            d = per_sample_dice(mask_logits[i], mask_gt[i])
            px_err = per_sample_px_err(coords[i], presence[i], kp_gt[i], kp_valid_gt[i], img_size)
            score = eval_composite_score(d, px_err, px_err_target)
            row = {"frame_path": batch["frame_path"][i], "dice": d, "mean_px_err": px_err, "score": score}
            sample_rows.append(row)
            record = {**row,
                      "image": image[i].cpu(), "mask_gt": mask_gt[i].cpu(), "pred_mask": pred_mask[i].cpu(),
                      "coords": coords[i].cpu(), "presence": presence[i].cpu(),
                      "kp_gt": kp_gt[i].cpu(), "kp_valid_gt": kp_valid_gt[i].cpu()}

            if random_saved < n_qualitative:
                save_figure(record, output_dir / "qualitative" / "random" / f"sample_{random_saved:03d}.png",
                            img_size)
                random_saved += 1

            t = next(tiebreak)
            for heap, key in ((best_heap, score), (worst_heap, -score)):
                if len(heap) < n_best_worst:
                    heapq.heappush(heap, (key, t, record))
                elif key > heap[0][0]:
                    heapq.heapreplace(heap, (key, t, record))

    df_batch = pd.DataFrame(batch_metrics)
    summary = df_batch.mean(numeric_only=True).to_dict()
    df_samples = pd.DataFrame(sample_rows)
    df_samples.to_csv(output_dir / "per_sample_metrics.csv", index=False)
    df_batch.to_csv(output_dir / "per_batch_metrics.csv", index=False)
    with open(output_dir / "summary_metrics.json", "w") as f:
        json.dump(summary, f, indent=4)
    print("summary:", json.dumps(summary, indent=2))

    best = [r for _, _, r in sorted(best_heap, key=lambda e: e[0], reverse=True)]    # highest first
    worst = [r for _, _, r in sorted(worst_heap, key=lambda e: e[0], reverse=True)]  # lowest first
    for rank, rec in enumerate(worst):
        save_figure(rec, output_dir / "qualitative" / "worst" / f"rank_{rank + 1:02d}.png", img_size,
                    title_prefix=f"[worst {rank + 1}] ")
    for rank, rec in enumerate(best):
        save_figure(rec, output_dir / "qualitative" / "best" / f"rank_{rank + 1:02d}.png", img_size,
                    title_prefix=f"[best {rank + 1}] ")

    cols = ["frame_path", "dice", "mean_px_err", "score"]
    print(f"\n-- top-{n_best_worst} best --")
    print(df_samples.nlargest(n_best_worst, "score")[cols].to_string(index=False))
    print(f"\n-- top-{n_best_worst} worst --")
    print(df_samples.nsmallest(n_best_worst, "score")[cols].to_string(index=False))
    return summary


# ---- diagnostics ---------------------------------------------------------------
@torch.no_grad()
def heatmap_diagnostics(model, loader, device, n_separation: int = 8) -> None:
    """
    Peak confidence before thresholding (useful for choosing presence_thresh), and
    tail/tip peak distance for the first samples (detects both heads firing on one spot).
    """
    model.eval()
    peaks, shown = [], 0
    for batch in loader:
        _, heatmap_logits = model(batch["image"].to(device))
        coords, _, max_vals = decode_heatmap(heatmap_logits, presence_thresh=0.0)
        peaks.append(max_vals.cpu().numpy())
        for i in range(coords.shape[0]):
            if shown < n_separation:
                tail, tip = coords[i, 0].cpu().numpy(), coords[i, 1].cpu().numpy()
                print(f"  sample {shown}: tail={tail}, tip={tip}, "
                      f"peak_distance_px={np.linalg.norm(tail - tip):.1f}")
                shown += 1
    peaks = np.concatenate(peaks, axis=0)
    for k, name in enumerate(("tail", "tip")):
        print(f"  {name} peak confidence: mean {peaks[:, k].mean():.3f}  median {np.median(peaks[:, k]):.3f}")


def main():
    parser = config_parser(__doc__)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out", default=None, help="Results directory.")
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    cfg = Config.load(args.config, args.overrides)

    device = resolve_device(cfg.device)
    ckpt_path = Path(args.checkpoint or Path(cfg.output_dir) / "best_model.pt")
    out_dir = Path(args.out or Path(cfg.output_dir) / f"{args.split}_eval")

    model = build_model(cfg, pretrained=False)
    info = load_checkpoint(ckpt_path, model, map_location=device)
    model.to(device)
    print(f"loaded {ckpt_path}" + (f" (epoch {info['epoch']}, val_score {info['val_score']:.4f})"
                                   if "epoch" in info else ""))

    loader = build_loader(cfg, build_dataset(cfg, args.split, augment=False), shuffle=False,
                          pin_memory=device.type == "cuda")
    evaluate(model, loader, out_dir, device, img_size=cfg.img_size, presence_thresh=cfg.presence_thresh,
             px_err_target=cfg.px_err_target, n_qualitative=cfg.n_qualitative, n_best_worst=cfg.n_best_worst)
    if args.diagnostics:
        print(f"\n== {args.split} heatmap diagnostics ==")
        heatmap_diagnostics(model, loader, device)


if __name__ == "__main__":
    main()
