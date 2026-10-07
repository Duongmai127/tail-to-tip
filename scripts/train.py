"""
Train the needle segmentation + keypoint model.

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
from curved_needle_tracking.losses import NeedleLoss, ellipse_reg_scale
from curved_needle_tracking.metrics import combined_score, dice_score, keypoint_metrics
from curved_needle_tracking.model import build_model, save_checkpoint, set_encoder_trainable


def set_train_mode(model, encoder_frozen: bool) -> None:
    model.train()
    if encoder_frozen:
        # Keep the frozen encoder's BatchNorm running stats fixed too; otherwise
        # they keep drifting under model.train() even with requires_grad=False.
        model.unet.encoder.eval()


def run_epoch(model, loader, loss_fn, device, *, optimizer=None, scaler=None,
              encoder_frozen: bool = False, reg_scale: float = 0.0, use_amp: bool = False,
              img_size: int = 512, presence_thresh: float = 0.5) -> dict:
    """One pass over loader. Trains if an optimizer is given, otherwise evaluates."""
    train = optimizer is not None
    if train:
        set_train_mode(model, encoder_frozen)
    else:
        model.eval()

    sums = dict(loss=0.0, dice=0.0, presence_acc=0.0, ell_shape=0.0, ell_kp=0.0)
    px_err_sum, px_err_batches, n_batches = 0.0, 0, 0
    nb = device.type == "cuda"

    for batch in tqdm(loader, desc="train" if train else "val", leave=False):
        image = batch["image"].to(device, non_blocking=nb)
        mask_gt = batch["mask"].to(device, non_blocking=nb)
        heatmap_gt = batch["heatmap"].to(device, non_blocking=nb)
        kp_gt = batch["keypoints"].to(device, non_blocking=nb)
        kp_valid_gt = batch["kp_valid"].to(device, non_blocking=nb)

        with torch.set_grad_enabled(train):
            with autocast(device, use_amp):
                mask_logits, heatmap_logits = model(image)
                loss, logs = loss_fn(mask_logits, heatmap_logits, mask_gt, heatmap_gt,
                                     kp_valid=kp_valid_gt, reg_scale=reg_scale)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        kpm = keypoint_metrics(heatmap_logits.detach(), kp_gt, kp_valid_gt, img_size, presence_thresh)
        sums["loss"] += loss.item()
        sums["dice"] += dice_score(mask_logits.detach(), mask_gt)
        sums["presence_acc"] += kpm["presence_acc"]
        sums["ell_shape"] += logs["loss_ell_shape"]
        sums["ell_kp"] += logs["loss_ell_kp"]
        if not np.isnan(kpm["mean_px_err"]):
            px_err_sum += kpm["mean_px_err"]
            px_err_batches += 1
        n_batches += 1

    out = {k: v / max(n_batches, 1) for k, v in sums.items()}
    out["mean_px_err"] = px_err_sum / px_err_batches if px_err_batches else float("nan")
    return out


def _fmt(m: dict) -> str:
    return (f"loss={m['loss']:.4f} dice={m['dice']:.4f} presence_acc={m['presence_acc']:.4f} "
            f"px_err={m['mean_px_err']:.2f} ell_shape={m['ell_shape']:.2f}px ell_kp={m['ell_kp']:.2f}px")


def fit(cfg: Config) -> Path:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = cfg.amp and device.type == "cuda"
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.yaml")
    print(f"device={device} amp={use_amp} output_dir={out_dir}")

    pin = device.type == "cuda"
    train_loader = build_loader(cfg, build_dataset(cfg, "train"), shuffle=True, pin_memory=pin)
    val_loader = build_loader(cfg, build_dataset(cfg, "val"), shuffle=False, pin_memory=pin)
    print(f"train: {len(train_loader.dataset)} samples, val: {len(val_loader.dataset)} samples")

    model = build_model(cfg).to(device)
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
        reg_scale = ellipse_reg_scale(epoch, cfg)

        common = dict(use_amp=use_amp, img_size=cfg.img_size,
                      presence_thresh=cfg.presence_thresh, reg_scale=reg_scale)
        train_m = run_epoch(model, train_loader, loss_fn, device, optimizer=optimizer,
                            scaler=scaler, encoder_frozen=encoder_frozen, **common)
        # val uses the same reg scale so val_loss stays comparable to train_loss
        val_m = run_epoch(model, val_loader, loss_fn, device, **common)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val_score = combined_score(val_m, cfg.px_err_target)
        print(f"epoch {epoch} (lr={lr:.2e}, ell_scale={reg_scale:.2f})\n"
              f"  train: {_fmt(train_m)}\n  val:   {_fmt(val_m)}  score={val_score:.4f}")

        row = {"epoch": epoch, "lr": lr, "ell_scale": reg_scale, "val_score": val_score,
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
