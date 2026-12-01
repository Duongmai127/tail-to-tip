"""
Segmentation + keypoint losses, the visibility head, false-end negatives, and the scheduled
ellipse regularizer.

    total = L_seg                                  Dice + BCE on the needle mask
          + w_kp   * L_kp                          "mse": weighted MSE (baseline)
                                                   "focal": CenterNet focal loss
          + w_pres * L_presence                    BCE of the visibility logits (if the head exists), targets
                                                   optionally label-smoothed (presence_label_smoothing)
          + w_fe   * L_false_end                   -log(1 - p) of the heatmaps at false ends
          + s(epoch) * (w_shape * L_ell_shape + w_ellkp * L_ell_kp)     ellipse regularizer
          + w_dino * L_distill                     BCE(prior head, DINOv3 S_needle) on frames with a teacher map
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ellipse_regularizer import ellipse_regularizer


def heatmap_loss_fn(heatmap_pred, heatmap_gt, pos_weight: float = 50.0):
    """
    Weighted MSE on the heatmap (baseline). The weight upweights pixels near the gaussian
    peak so the loss isn't dominated by the all-zero background. Side effect: a false peak
    costs ~pos_weight times less than a missed one.
    """
    weights = 1.0 + pos_weight * heatmap_gt
    return (((heatmap_pred - heatmap_gt) ** 2) * weights).mean()


def focal_heatmap_loss(heatmap_logits, heatmap_gt, alpha: float = 2.0, beta: float = 4.0):
    """
    Penalty-reduced pixel-wise focal loss (CornerNet, Law & Deng 2018; CenterNet, Zhou et al.
    2019), normalized by the number of keypoints in the batch.

        positive pixel (GT peak):  -(1 - p)^alpha * log(p)
        every other pixel:         -(1 - y)^beta * p^alpha * log(1 - p)

    The positive is the peak pixel of each channel whose keypoint is visible (>= 0.999 of the
    channel max, so a sub-pixel keypoint still has one). A hidden keypoint's channel is all
    negatives, and a confident false peak there costs about as much as a missed keypoint.
    """
    x, y = heatmap_logits.float(), heatmap_gt.float()
    ymax = y.flatten(2).amax(-1)[..., None, None]
    pos = (y >= 0.999 * ymax) & (ymax > 0.5)
    p = torch.sigmoid(x)
    pos_loss = -((1 - p) ** alpha * F.logsigmoid(x))[pos].sum()
    neg_loss = -(((1 - y) ** beta) * p ** alpha * F.logsigmoid(-x))[~pos].sum()
    return (pos_loss + neg_loss) / pos.sum().clamp_min(1)


def false_end_loss(heatmap_logits, false_end_map):
    """-log(1 - p) of each heatmap channel, averaged with the false-end gaussians as weights."""
    w = false_end_map.float()
    total = w.sum()
    if total <= 0:
        return heatmap_logits.new_zeros(()).float()
    return (w * -F.logsigmoid(-heatmap_logits.float())).sum() / total


def distill_loss(prior_logits, target, valid=None, mask_gt=None, gt_union: bool = False,
                 neg_thresh: float = 0.0, neg_weight: float = 1.0):
    """
    Soft-target BCE between the prior head and the teacher map, averaged over frames that have one.
    gt_union: target = max(teacher, GT mask), so needle the teacher misses (specular flares, the
    stent video) is never pushed down. neg_weight: pixels where the teacher is confident background
    (< neg_thresh) AND the GT is background (thread, stent struts, jaw edges) weigh neg_weight.
    """
    t = target.float()
    w = torch.ones_like(t)
    if mask_gt is not None:
        g = mask_gt.float()
        if gt_union:
            t = torch.maximum(t, g)
        if neg_weight != 1.0:
            w = torch.where((target.float() < neg_thresh) & (g < 0.5), torch.full_like(w, neg_weight), w)
    bce = F.binary_cross_entropy_with_logits(prior_logits.float(), t, reduction="none")
    per = (w * bce).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3))
    if valid is None:
        return per.mean()
    v = valid.float()
    return (per * v).sum() / v.sum().clamp_min(1)


def ellipse_reg_scale(epoch: int, cfg) -> float:
    """0 before ell_start_epoch, then a linear ramp up to 1 over ell_ramp_epochs."""
    if epoch < cfg.ell_start_epoch:
        return 0.0
    return min(1.0, (epoch - cfg.ell_start_epoch + 1) / max(cfg.ell_ramp_epochs, 1))


class NeedleLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.kp_loss not in ("mse", "focal"):
            raise ValueError(f"kp_loss must be 'mse' or 'focal', got {cfg.kp_loss!r}")
        self.cfg = cfg
        self.dice = smp.losses.DiceLoss(mode="binary")
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, mask_logits, heatmap_logits, mask_gt, heatmap_gt,
                kp_valid=None, reg_scale: float = 0.0, presence_logits=None, false_end_map=None,
                prior_logits=None, dino_prior=None, dino_prior_valid=None):
        c = self.cfg
        loss_seg = self.dice(mask_logits, mask_gt) + self.bce(mask_logits, mask_gt)
        if c.kp_loss == "focal":
            loss_kp = focal_heatmap_loss(heatmap_logits, heatmap_gt, c.focal_alpha, c.focal_beta)
            total = loss_seg + c.kp_focal_weight * loss_kp
        else:
            loss_kp = heatmap_loss_fn(torch.sigmoid(heatmap_logits), heatmap_gt, c.kp_heatmap_pos_weight)
            total = loss_seg + c.kp_heatmap_weight * loss_kp

        logs = {"loss_seg": loss_seg.item(), "loss_kp_heatmap": loss_kp.item(),
                "loss_presence": 0.0, "loss_false_end": 0.0, "loss_distill": 0.0,
                "loss_ell_shape": 0.0, "loss_ell_kp": 0.0, "ell_n_valid": 0}

        if presence_logits is not None and kp_valid is not None:
            eps = getattr(c, "presence_label_smoothing", 0.0)
            target = kp_valid.float() * (1 - eps) + 0.5 * eps          # 0/1 -> eps/2 / 1 - eps/2
            loss_pres = F.binary_cross_entropy_with_logits(presence_logits.float(), target)
            total = total + c.presence_weight * loss_pres
            logs["loss_presence"] = loss_pres.item()

        if c.false_end_weight > 0 and false_end_map is not None:
            loss_fe = false_end_loss(heatmap_logits, false_end_map)
            total = total + c.false_end_weight * loss_fe
            logs["loss_false_end"] = loss_fe.item()

        if c.dino_distill_weight > 0 and prior_logits is not None and dino_prior is not None:
            loss_d = distill_loss(prior_logits, dino_prior, dino_prior_valid, mask_gt, c.dino_distill_gt_union,
                                  c.dino_distill_neg_thresh, c.dino_distill_neg_weight)
            total = total + c.dino_distill_weight * loss_d
            logs["loss_distill"] = loss_d.item()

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
