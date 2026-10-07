"""Segmentation + heatmap losses, plus the scheduled ellipse regularizer."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from .ellipse_regularizer import ellipse_regularizer


def heatmap_loss_fn(heatmap_pred, heatmap_gt, pos_weight: float = 50.0):
    """
    Weighted MSE on the heatmap. The weight upweights pixels near the gaussian
    peak so the loss isn't dominated by the huge all-zero background, which
    would otherwise let the model collapse to predicting ~0 everywhere.
    """
    weights = 1.0 + pos_weight * heatmap_gt
    return (((heatmap_pred - heatmap_gt) ** 2) * weights).mean()


def ellipse_reg_scale(epoch: int, cfg) -> float:
    """0 before ell_start_epoch, then a linear ramp up to 1 over ell_ramp_epochs."""
    if epoch < cfg.ell_start_epoch:
        return 0.0
    return min(1.0, (epoch - cfg.ell_start_epoch + 1) / max(cfg.ell_ramp_epochs, 1))


class NeedleLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.dice = smp.losses.DiceLoss(mode="binary")
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, mask_logits, heatmap_logits, mask_gt, heatmap_gt,
                kp_valid=None, reg_scale: float = 0.0):
        c = self.cfg
        loss_seg = self.dice(mask_logits, mask_gt) + self.bce(mask_logits, mask_gt)
        loss_kp = heatmap_loss_fn(torch.sigmoid(heatmap_logits), heatmap_gt, c.kp_heatmap_pos_weight)
        total = loss_seg + c.kp_heatmap_weight * loss_kp

        logs = {"loss_seg": loss_seg.item(), "loss_kp_heatmap": loss_kp.item(),
                "loss_ell_shape": 0.0, "loss_ell_kp": 0.0, "ell_n_valid": 0}

        # Skipped entirely while the scale is 0 (no extra compute)
        if reg_scale > 0 and kp_valid is not None:
            loss_shape, loss_ell_kp, n_valid = ellipse_regularizer(
                mask_logits, heatmap_logits, mask_gt, kp_valid,
                pool=c.ell_pool, prob_floor=c.ell_prob_floor, min_gt_pixels=c.ell_min_gt_pixels,
                min_pred_pixels=c.ell_min_pred_pixels, min_sample_dice=c.ell_min_sample_dice,
                kp_radius=c.ell_kp_radius, huber_delta_px=c.ell_huber_delta_px,
                detach_conic_for_kp=c.ell_detach_conic_for_kp)
            total = total + reg_scale * (c.ell_shape_weight * loss_shape + c.ell_kp_weight * loss_ell_kp)
            logs.update(loss_ell_shape=loss_shape.item(), loss_ell_kp=loss_ell_kp.item(),
                        ell_n_valid=n_valid)

        return total, logs
