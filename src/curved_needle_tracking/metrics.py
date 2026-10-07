"""Segmentation and keypoint metrics, plus the scores used for model selection."""

from __future__ import annotations

import numpy as np
import torch

KP_NAMES = ("tail", "tip")


@torch.no_grad()
def dice_score(mask_logits, mask_gt, thresh: float = 0.5, eps: float = 1e-6) -> float:
    pred = (torch.sigmoid(mask_logits) > thresh).float()
    intersection = (pred * mask_gt).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + mask_gt.sum(dim=(1, 2, 3))
    return ((2 * intersection + eps) / (union + eps)).mean().item()


@torch.no_grad()
def decode_heatmap(heatmap_logits, presence_thresh: float = 0.5):
    """Argmax decode -> (coords [B,K,2] px at heatmap resolution, presence [B,K], peak [B,K])."""
    heatmap_pred = torch.sigmoid(heatmap_logits)
    B, K, H, W = heatmap_pred.shape
    max_vals, max_idx = heatmap_pred.view(B, K, -1).max(dim=2)
    ys = (max_idx // W).float()
    xs = (max_idx % W).float()
    coords = torch.stack([xs, ys], dim=2)
    presence = (max_vals > presence_thresh).float()
    return coords, presence, max_vals


def _per_kp_errors(coords, kp_gt, img_size):
    gt = kp_gt.view(-1, 2, 2)
    return ((coords / img_size - gt) * img_size).pow(2).sum(dim=2).sqrt()  # [B,2] px


@torch.no_grad()
def keypoint_metrics(heatmap_logits, kp_gt, kp_valid_gt, img_size: int, presence_thresh: float = 0.5):
    coords, presence, _ = decode_heatmap(heatmap_logits, presence_thresh)
    presence_acc = (presence == kp_valid_gt).float().mean().item()
    both_visible = presence * kp_valid_gt
    err = _per_kp_errors(coords, kp_gt, img_size)
    n = both_visible.sum().item()
    mean_px_err = (err * both_visible).sum().item() / n if n > 0 else float("nan")
    return {"presence_acc": presence_acc, "mean_px_err": mean_px_err}


@torch.no_grad()
def keypoint_metrics_per_kp(heatmap_logits, kp_gt, kp_valid_gt, img_size: int, presence_thresh: float = 0.5):
    coords, presence, _ = decode_heatmap(heatmap_logits, presence_thresh)
    both_visible = presence * kp_valid_gt
    err = _per_kp_errors(coords, kp_gt, img_size)
    results = {}
    for k, name in enumerate(KP_NAMES):
        results[f"{name}_presence_acc"] = (presence[:, k] == kp_valid_gt[:, k]).float().mean().item()
        n = both_visible[:, k].sum().item()
        results[f"{name}_px_err"] = (err[:, k] * both_visible[:, k]).sum().item() / n if n > 0 else float("nan")
    return results


# ---- per-sample (evaluation) -------------------------------------------------
def per_sample_dice(mask_logit, mask_gt, thresh: float = 0.5, eps: float = 1e-6) -> float:
    pred = (torch.sigmoid(mask_logit) > thresh).float()
    return ((2 * (pred * mask_gt).sum() + eps) / (pred.sum() + mask_gt.sum() + eps)).item()


def per_sample_px_err(coords_i, presence_i, kp_gt_i, kp_valid_gt_i, img_size: int) -> float:
    """Mean pixel error for one sample; NaN if no keypoint is both predicted and visible."""
    both = presence_i * kp_valid_gt_i
    if both.sum() == 0:
        return float("nan")
    err = ((coords_i / img_size - kp_gt_i.view(2, 2)) * img_size).pow(2).sum(dim=1).sqrt()
    return (err * both).sum().item() / both.sum().item()


# ---- scores ------------------------------------------------------------------
def _px_penalty(px_err: float, px_err_target: float) -> float:
    return 0.0 if np.isnan(px_err) else min(px_err / px_err_target, 1.0)


def combined_score(metrics: dict, px_err_target: float = 10.0) -> float:
    """Validation score for checkpoint selection (higher = better)."""
    return metrics["dice"] + 0.5 * metrics["presence_acc"] - 0.5 * _px_penalty(metrics["mean_px_err"], px_err_target)


def eval_composite_score(dice: float, px_err: float, px_err_target: float = 10.0) -> float:
    """Per-sample score for best/worst ranking (higher = better)."""
    return dice - _px_penalty(px_err, px_err_target)
