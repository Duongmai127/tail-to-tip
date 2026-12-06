"""
Train the needle segmentation + keypoint model (optionally with the ordered-shaft heads:
shaft_fields, polyline_head; see docs/ordered_shaft/README.md).

    python scripts/train.py [--config my.yaml] [--set lr=3e-4 output_dir=outputs/exp2]

Writes to output_dir: best_model.pt, last_model.pt, history.csv, config.yaml.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from curved_needle_tracking.config import Config, autocast, config_parser, resolve_device, seed_everything
from curved_needle_tracking.dataset import build_dataset, build_loader
from curved_needle_tracking.losses import NeedleLoss
from curved_needle_tracking.metrics import (EndpointStats, MaskStats, dice_score, eval_peak_thresh,
                                            keypoint_metrics, selection_score)
from curved_needle_tracking.model import build_model, save_checkpoint, set_encoder_trainable
from curved_needle_tracking.polyline import POLY_TARGET_KEYS, frame_metrics, poly_reg_scale, summarize

AUX_TARGET_KEYS = ("centerline_heatmap", "direction", "direction_weight", *POLY_TARGET_KEYS)
AUX_LOG_PREFIXES = ("loss_field", "loss_poly", "reg_")


class PolyStats:
    """Polyline metrics over a validation pass (px at the reference size)."""

    def __init__(self, cfg):
        self.cfg, self.rows = cfg, []
        self.scale = cfg.metric_ref_size / cfg.img_size

    @torch.no_grad()
    def update(self, poly: dict, t: dict) -> None:
        c = self.cfg
        P = poly["points"][-1].float().cpu().numpy()
        brk, ends = poly["breaks"].float().cpu().numpy(), poly["ends"].float().cpu().numpy()
        g = {k: t[k].cpu().numpy() for k in POLY_TARGET_KEYS}
        for b in np.nonzero(g["poly_valid"] > 0.5)[0]:
            self.rows.append(frame_metrics(P[b], brk[b], ends[b], g["poly_points"][b], g["poly_breaks"][b],
                                           g["poly_ends"][b], g["poly_dense"][b], g["poly_dense_piece"][b],
                                           bool(g["poly_oriented"][b] > 0.5), c.poly_tol_px,
                                           c.poly_break_tol_px, self.scale, c.poly_break_thresh,
                                           c.poly_break_merge))

    def compute(self) -> dict:
        return summarize(self.rows, self.cfg.poly_tol_px)


def set_train_mode(model, encoder_frozen: bool) -> None:
    model.train()
    if encoder_frozen:
        # Keep the frozen encoder's BatchNorm running stats fixed too; otherwise
        # they keep drifting under model.train() even with requires_grad=False.
        model.unet.encoder.eval()


def run_epoch(model, loader, loss_fn, device, *, optimizer=None, scaler=None, forward=None,
              channels_last: bool = False,
              encoder_frozen: bool = False, use_amp: bool = False,
              img_size: int = 512, presence_thresh: float = 0.5, near_px: float = 15.0,
              presence_from_head: bool = False, peak_thresh=None, scale: float = 1.0,
              kp_tol=(6.0, 4.0), ref_size: int = 512, want_aux: bool = False,
              poly_reg: float = 0.0, cfg=None) -> dict:
    """One pass over loader. Trains if an optimizer is given, otherwise evaluates
    (and then also reports the endpoint flip / false-endpoint rates of EndpointStats)."""
    train = optimizer is not None
    if train:
        set_train_mode(model, encoder_frozen)
    else:
        model.eval()

    sums = dict(loss=0.0, dice=0.0, presence_acc=0.0, loss_seg=0.0, loss_kp=0.0, loss_presence=0.0,
                loss_false_end=0.0)
    px_err_sum, px_err_batches, n_batches = 0.0, 0, 0
    nb = device.type == "cuda"
    endpoint = None if train else EndpointStats(img_size, presence_thresh, near_px, peak_thresh, scale, kp_tol)
    masks = None if train else MaskStats(img_size, ref_size)
    polys = None if train or cfg is None or not cfg.polyline_head else PolyStats(cfg)
    if want_aux and cfg is not None:            # fixed columns from epoch 0 (history.csv keeps its header)
        keys = ["loss_field_heat", "loss_field_tangent"] if cfg.shaft_fields else []
        if cfg.polyline_head:
            keys += [f"loss_poly_{k}" for k in ("pts", "curve", "brk", "end")]
            if cfg.poly_reg in ("convex", "convex_ellipse"):
                keys += ["reg_convex", "reg_convex_n"]
            if cfg.poly_reg in ("ellipse", "ellipse_strict", "convex_ellipse"):
                keys += ["reg_ellipse", "reg_ellipse_n"]
        sums.update({k: 0.0 for k in keys})

    for batch in tqdm(loader, desc="train" if train else "val", leave=False):
        image = batch["image"].to(device, non_blocking=nb)
        if channels_last:
            image = image.contiguous(memory_format=torch.channels_last)
        mask_gt = batch["mask"].to(device, non_blocking=nb)
        heatmap_gt = batch["heatmap"].to(device, non_blocking=nb)
        kp_gt = batch["keypoints"].to(device, non_blocking=nb)
        kp_valid_gt = batch["kp_valid"].to(device, non_blocking=nb)
        fe_map = batch["false_end_map"].to(device, non_blocking=nb) if "false_end_map" in batch else None
        targets = {k: batch[k].to(device, non_blocking=nb) for k in AUX_TARGET_KEYS if k in batch} if want_aux else None

        with torch.set_grad_enabled(train):
            with autocast(device, use_amp):
                # `forward or model` would call len() on a torch.compile wrapper, which raises
                out = (forward if forward is not None else model)(image, return_aux=want_aux)
                mask_logits, heatmap_logits, presence_logits = out[:3]
                aux = out[3] if want_aux else None
                loss, logs = loss_fn(mask_logits, heatmap_logits, mask_gt, heatmap_gt, kp_valid=kp_valid_gt,
                                     presence_logits=presence_logits, false_end_map=fe_map,
                                     aux=aux, targets=targets, poly_reg_scale=poly_reg)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        pres = presence_logits.detach() if presence_from_head and presence_logits is not None else None
        kpm = keypoint_metrics(heatmap_logits.detach(), kp_gt, kp_valid_gt, img_size, presence_thresh, pres,
                               peak_thresh if pres is not None else None, scale)
        if endpoint is not None:
            endpoint.update(heatmap_logits.detach(), kp_gt, kp_valid_gt, pres)
            masks.update(mask_logits.detach(), mask_gt)
        sums["loss"] += loss.item()
        sums["dice"] += dice_score(mask_logits.detach(), mask_gt)
        sums["presence_acc"] += kpm["presence_acc"]
        sums["loss_seg"] += logs["loss_seg"]
        sums["loss_kp"] += logs["loss_kp_heatmap"]
        sums["loss_presence"] += logs["loss_presence"]
        sums["loss_false_end"] += logs["loss_false_end"]
        for k, v in logs.items():
            if k.startswith(AUX_LOG_PREFIXES):
                sums[k] = sums.get(k, 0.0) + v
        if polys is not None and aux is not None and aux.get("poly") is not None:
            polys.update(aux["poly"], targets)
        if not np.isnan(kpm["mean_px_err"]):
            px_err_sum += kpm["mean_px_err"]
            px_err_batches += 1
        n_batches += 1

    out = {k: v / max(n_batches, 1) for k, v in sums.items()}
    out["mean_px_err"] = px_err_sum / px_err_batches if px_err_batches else float("nan")
    if endpoint is not None:
        out.update(endpoint.compute())
        out.update(masks.compute())
    if polys is not None:
        out.update(polys.compute())
    return out


def _fmt(m: dict) -> str:
    s = (f"loss={m['loss']:.4f} (seg {m['loss_seg']:.3f} kp {m['loss_kp']:.4f} pres {m['loss_presence']:.3f} "
         f"fe {m['loss_false_end']:.3f}) dice={m['dice']:.4f} presence_acc={m['presence_acc']:.4f} "
         f"px_err={m['mean_px_err']:.2f}")
    if "flip_rate" in m:
        s += (f"\n         flip={m['flip_rate']:.4f} id_err={m['identity_error_rate']:.4f} "
              f"id_err_single={m['identity_error_rate_single']:.4f} "
              f"tip_false={m['tip_false_rate']:.4f} tail_false={m['tail_false_rate']:.4f} "
              f"tip_miss={m['tip_miss_rate']:.4f} tail_miss={m['tail_miss_rate']:.4f}"
              f"\n         F1 tail={m['tail_f1']:.4f} tip={m['tip_f1']:.4f} (within {m['tail_tol_px']:g}/{m['tip_tol_px']:g} px) "
              f"PCK@4 tail={m['tail_pck@4']:.4f} tip={m['tip_pck@4']:.4f} | mask: dice_tol={m['mask_dice_tol']:.4f} "
              f"prec={m['mask_precision']:.4f} rec={m['mask_recall']:.4f} clDice={m['mask_cl_dice']:.4f} "
              f"cl_rec={m['mask_cl_recall']:.4f}")
    aux = [f"{k[5:] if k.startswith('loss_') else k} {v:.3f}" for k, v in m.items() if k.startswith(AUX_LOG_PREFIXES)]
    if aux:
        s += "\n         shaft: " + " ".join(aux)
    poly = [k for k in m if k.startswith("poly_curve_f1@") and "pieces" not in k]
    if poly:
        s += ("\n         polyline: " + " ".join(f"F1@{k.split('@')[1]}={m[k]:.4f}" for k in poly)
              + f" chamfer={m['poly_chamfer_px']:.2f}px order_flip={m['poly_order_flip_rate']:.4f}"
              f" break_F1={m['poly_break_f1']:.4f} end_acc={m['poly_end0_type_acc']:.3f}/{m['poly_endK_type_acc']:.3f}")
    return s


def fit(cfg: Config) -> Path:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = cfg.amp and device.type == "cuda"
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.yaml")
    print(f"device={device} amp={use_amp} output_dir={out_dir}")

    pin = device.type == "cuda"
    train_loader = build_loader(cfg, build_dataset(cfg, "train", frame_stride=cfg.frame_stride), shuffle=True,
                                pin_memory=pin)
    val_loader = build_loader(cfg, build_dataset(cfg, "val", frame_stride=cfg.frame_stride), shuffle=False,
                              pin_memory=pin)
    print(f"train: {len(train_loader.dataset)} samples, val: {len(val_loader.dataset)} samples"
          + (f" (every {cfg.frame_stride}th frame per video)" if cfg.frame_stride > 1 else ""))

    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    model = build_model(cfg).to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    # the compiled wrapper shares parameters with `model`; checkpoints are saved from `model`
    forward = torch.compile(model) if cfg.compile_model else model
    set_encoder_trainable(model, cfg.freeze_encoder_epochs <= 0)
    loss_fn = NeedleLoss(cfg)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    wandb = None
    if cfg.use_wandb:
        import wandb as _wandb
        wandb = _wandb
        wandb.init(project=cfg.wandb_project, config=cfg.to_dict(), dir=str(out_dir))

    best_path, last_path = out_dir / "best_model.pt", out_dir / "last_model.pt"
    history_path = out_dir / "history.csv"
    history_path.unlink(missing_ok=True)   # a new run starts a fresh history
    best_score, epochs_without_improvement = -math.inf, 0

    for epoch in range(cfg.epochs):
        if epoch == cfg.freeze_encoder_epochs and epoch > 0:
            set_encoder_trainable(model, True)
            print(f"epoch {epoch}: unfreezing encoder")
        encoder_frozen = epoch < cfg.freeze_encoder_epochs
        poly_reg = poly_reg_scale(epoch, cfg) if cfg.polyline_head else 0.0

        common = dict(use_amp=use_amp, img_size=cfg.img_size, forward=forward, channels_last=cfg.channels_last,
                      presence_thresh=cfg.presence_thresh, near_px=cfg.id_near_px,
                      presence_from_head=cfg.presence_source in ("head", "head_and_peak"),
                      peak_thresh=eval_peak_thresh(cfg), scale=cfg.metric_ref_size / cfg.img_size,
                      kp_tol=cfg.kp_tol_px, ref_size=cfg.metric_ref_size,
                      want_aux=cfg.shaft_fields or cfg.polyline_head, poly_reg=poly_reg, cfg=cfg)
        train_m = run_epoch(model, train_loader, loss_fn, device, optimizer=optimizer,
                            scaler=scaler, encoder_frozen=encoder_frozen, **common)
        # val uses the same prior scale so val_loss stays comparable to train_loss
        val_m = run_epoch(model, val_loader, loss_fn, device, **common)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val_score = selection_score(val_m, cfg)
        print(f"epoch {epoch} (lr={lr:.2e}, poly_reg_scale={poly_reg:.2f})\n"
              f"  train: {_fmt(train_m)}\n  val:   {_fmt(val_m)}  score={val_score:.4f}")

        row = {"epoch": epoch, "lr": lr, "poly_reg_scale": poly_reg, "val_score": val_score,
               **{f"train_{k}": v for k, v in train_m.items()},
               **{f"val_{k}": v for k, v in val_m.items()}}
        new_file = not history_path.exists()
        with open(history_path, "a", newline="") as f:
            writer = csv.DictWriter(f, list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        if wandb is not None:
            wandb.log(row)

        save_checkpoint(last_path, model, epoch=epoch, val_score=val_score, config=cfg.to_dict())
        if val_score > best_score:
            best_score, epochs_without_improvement = val_score, 0
            save_checkpoint(best_path, model, epoch=epoch, val_score=val_score, config=cfg.to_dict())
            print(f"  new best model (score={val_score:.4f}) -> {best_path}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= cfg.early_stop_patience:
            print(f"epoch {epoch}: no improvement for {cfg.early_stop_patience} epochs, stopping early")
            break

    if wandb is not None:
        wandb.finish()
    print(f"best val score {best_score:.4f} -> {best_path}")
    return best_path


def main():
    args = config_parser(__doc__).parse_args()
    fit(Config.load(args.config, args.overrides))


if __name__ == "__main__":
    main()
