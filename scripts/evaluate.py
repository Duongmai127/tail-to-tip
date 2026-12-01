"""
Evaluate a checkpoint on a split: one model pass, the visibility decision (with optional
temporal smoothing along each sequence), all metrics, and figures.

    python scripts/evaluate.py --config configs/local/final.yaml --split test
    python scripts/evaluate.py --config my.yaml --checkpoint other.pt --split val --diagnostics

Checkpoint: --checkpoint, else cfg.checkpoint, else <output_dir>/best_model.pt.
Visibility: cfg.presence_source / presence_thresh / peak_thresh, smoothed per
cfg.visibility_smoothing (none | majority | hysteresis), see evaluation.decide_visibility.

Writes (layout read by scripts/report_pdf.py):
  <output_dir>/<split>_eval/       summary_metrics.json, per_sample_metrics.csv,
                                   qualitative/{random,best,worst,identity_errors}/*.png
  <output_dir>/<split>_sequences/  per_frame.csv, per_sequence.csv, summary.json,
                                   threshold_sweep.csv, smoothing_sweep.csv
both with eval_config.yaml. Pixel values are in px of a metric_ref_size input.
--diagnostics also prints heatmap peak confidence and tail/tip peak separation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure  # OO API: works headless, no pyplot state

from curved_needle_tracking.config import Config, config_parser, resolve_device
from curved_needle_tracking.dataset import IMAGENET_MEAN, IMAGENET_STD, build_loader
from curved_needle_tracking.evaluation import (add_endpoint_errors, decide_visibility, frame_summary, gate_mask,
                                               load_model,
                                               per_sequence, predict_frames, rule_name, smoothing_sweep,
                                               temporal_summary, threshold_sweep)
from curved_needle_tracking.metrics import KP_NAMES, decode_heatmap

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


# ---- pipeline ------------------------------------------------------------------
SAMPLE_COLS = ("gt_visible", "identity_error", "flip", "tip_on_other", "tail_on_other", "tip_false", "tail_false",
               "tip_miss", "tail_miss", "tail_err_px", "tip_err_px", "tail_tp", "tip_tp")


def draw_figures(model, ds, df, cfg, device, out_dir: Path) -> None:
    """Re-run the model on a few frames and draw them with the DECIDED (smoothed) visibility."""
    n, nb = cfg.n_qualitative, cfg.n_best_worst
    picks = {"random": random.Random(0).sample(range(len(df)), min(n, len(df))),
             "best": df.nlargest(nb, "score").index.tolist(),
             "worst": df.nsmallest(nb, "score").index.tolist(),
             "identity_errors": df.index[df["identity_error"] == 1][:n].tolist()}
    s = cfg.img_size / cfg.metric_ref_size
    for cat, rows in picks.items():
        (out_dir / "qualitative" / cat).mkdir(parents=True, exist_ok=True)
        for rank, i in enumerate(rows):
            r = df.loc[i]
            sample = ds[int(r["idx"])]
            with torch.no_grad():
                mask_l, _, _, prior_l = model(sample["image"][None].to(device), return_prior=True)
            if cfg.mask_gate == "student":
                mask_l, _ = gate_mask(mask_l, torch.sigmoid(prior_l.float()), cfg.mask_gate_thresh)
            elif cfg.mask_gate == "teacher":
                mask_l, _ = gate_mask(mask_l, sample["dino_prior"][None].to(device), cfg.mask_gate_thresh)
            coords = torch.tensor([[r[f"{k}_pred_x"] * s, r[f"{k}_pred_y"] * s] for k in KP_NAMES])
            record = {"image": sample["image"], "mask_gt": sample["mask"], "frame_path": r["frame_path"],
                      "pred_mask": (torch.sigmoid(mask_l[0].float()) > 0.5).float().cpu(),
                      "coords": coords, "presence": torch.tensor([r["tail_present"], r["tip_present"]]),
                      "kp_gt": sample["keypoints"], "kp_valid_gt": sample["kp_valid"],
                      "dice": r["mask_dice"], "mean_px_err": r["mean_px_err"]}
            name = f"sample_{rank:03d}.png" if cat in ("random", "identity_errors") else f"rank_{rank + 1:02d}.png"
            prefix = {"best": f"[best {rank + 1}] ", "worst": f"[worst {rank + 1}] ",
                      "identity_errors": "[identity error] "}.get(cat, "")
            save_figure(record, out_dir / "qualitative" / cat / name, cfg.img_size, title_prefix=prefix)


def run_evaluation(cfg, split: str, checkpoint: Path, out_eval: Path | None, out_seq: Path | None,
                   figures: bool = True, diagnostics: bool = False) -> dict:
    device = resolve_device(cfg.device)
    model, info = load_model(cfg, checkpoint, device)
    print(f"loaded {checkpoint}" + (f" (epoch {info['epoch']})" if "epoch" in info else ""))
    raw, ds = predict_frames(model, cfg, split, device)
    print(f"visibility: {rule_name(cfg, raw['tip_presence_prob'].notna().any())}")
    df = decide_visibility(raw, cfg)
    df, e = add_endpoint_errors(df, cfg)
    df["mean_px_err"] = df[["tail_err_px", "tip_err_px"]].mean(axis=1)
    df["score"] = df["mask_dice"] - (df["mean_px_err"] / cfg.px_err_target).clip(upper=1).fillna(0)
    summary = frame_summary(df, e, cfg)
    per_seq = per_sequence(df)
    temporal = temporal_summary(per_seq)

    if out_eval is not None:
        out_eval.mkdir(parents=True, exist_ok=True)
        cfg.save(out_eval / "eval_config.yaml")
        (out_eval / "summary_metrics.json").write_text(json.dumps(summary, indent=2, default=float))
        cols = ["frame_path", "seq", "frame", "mask_dice", "mean_px_err", "score", *SAMPLE_COLS,
                *[c for c in df.columns if c.startswith("mask_") and c != "mask_dice"]]
        df[cols].rename(columns={"mask_dice": "dice"}).to_csv(out_eval / "per_sample_metrics.csv", index=False)
        if figures:
            draw_figures(model, ds, df, cfg, device, out_eval)
    if out_seq is not None:
        out_seq.mkdir(parents=True, exist_ok=True)
        cfg.save(out_seq / "eval_config.yaml")
        df.drop(columns=["frame_path"]).to_csv(out_seq / "per_frame.csv", index=False)
        per_seq.to_csv(out_seq / "per_sequence.csv", index=False)
        (out_seq / "summary.json").write_text(json.dumps(
            {"checkpoint": str(checkpoint), "split": split, "visibility_rule": summary["visibility_rule"],
             "frame_level": {k: v for k, v in summary.items() if not k.startswith("mask_")},
             "temporal": temporal}, indent=2, default=float))
        threshold_sweep(raw.sort_values(["seq", "frame"])).to_csv(out_seq / "threshold_sweep.csv", index=False)
        sm = smoothing_sweep(raw, cfg)
        sm.to_csv(out_seq / "smoothing_sweep.csv", index=False)
        print("\nvisibility smoothing sweep (same single-frame rule; rates in %):")
        pct = {c: (100 * sm[c]).round(1) for c in sm.columns if c.endswith("_rate")}
        print(sm.assign(**pct).round(2).to_string(index=False))

    show = ["dice", "mask_dice_tol", "mask_cl_dice", "tail_pck_loc@4", "tip_pck_loc@4", "tail_pck@4", "tip_pck@4",
            "tail_f1", "tip_f1", "tip_false_rate", "tip_miss_rate", "tail_false_rate", "tail_miss_rate",
            "identity_error_rate"]
    print("\n" + "\n".join(f"  {k:22s} {summary[k]:.4f}" for k in show))
    print(f"  tip visibility toggles / 100 pairs {temporal['tip_presence_toggles_per_100_pairs']:.2f} "
          f"(GT {temporal['tip_gt_visibility_toggles_per_100_pairs']:.2f}), identity episodes / 1000 frames "
          f"{temporal['identity_episodes_per_1000_frames']:.2f}")
    if diagnostics:
        print(f"\n== {split} heatmap diagnostics ==")
        heatmap_diagnostics(model, build_loader(cfg, ds, shuffle=False), device)
    print(f"wrote {out_eval or ''} {out_seq or ''}")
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
        _, heatmap_logits, _ = model(batch["image"].to(device))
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


def checkpoint_path(cfg, arg) -> Path:
    return Path(arg or cfg.checkpoint or Path(cfg.output_dir) / "best_model.pt")


def main():
    parser = config_parser(__doc__)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out", default=None, help="results root (default output_dir)")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    cfg = Config.load(args.config, args.overrides)
    root = Path(args.out or cfg.output_dir)
    run_evaluation(cfg, args.split, checkpoint_path(cfg, args.checkpoint), root / f"{args.split}_eval",
                   root / f"{args.split}_sequences", figures=not args.no_figures, diagnostics=args.diagnostics)


if __name__ == "__main__":
    main()
