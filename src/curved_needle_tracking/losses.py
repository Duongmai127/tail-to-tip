"""
Segmentation + keypoint losses, the visibility head, false-end negatives, and the ordered-shaft terms.

    total = L_seg                                  Dice + BCE on the needle mask
          + w_kp   * L_kp                          "mse": weighted MSE | "focal": CenterNet focal loss
          + w_pres * L_presence                    BCE of the visibility logits (if the head exists)
          + w_fe   * L_false_end                   -log(1 - p) of the heatmaps at false ends
    ordered visible shaft (shaft_fields / polyline_head, see polyline.py, docs/ordered_shaft/README.md):
          + w_heat * L_field_heat + w_tan * L_field_tangent          dense centerline heat (focal), tangent (1 - cos)
          + w_pts * L_poly_pts + w_curve * L_poly_curve              ordered points (Huber px), two-way curve distance
          + w_brk * L_poly_break + w_end * L_poly_end                breaks (BCE), end types (CE)
          + r(epoch) * L_shape_prior                                 poly_reg ablation: convexity / ellipse
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .polyline import field_losses, polyline_losses, shape_prior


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


class NeedleLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.kp_loss not in ("mse", "focal"):
            raise ValueError(f"kp_loss must be 'mse' or 'focal', got {cfg.kp_loss!r}")
        self.cfg = cfg
        self.dice = smp.losses.DiceLoss(mode="binary")
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, mask_logits, heatmap_logits, mask_gt, heatmap_gt,
                kp_valid=None, presence_logits=None, false_end_map=None, aux=None, targets=None,
                poly_reg_scale: float = 0.0):
        c = self.cfg
        loss_seg = self.dice(mask_logits, mask_gt) + self.bce(mask_logits, mask_gt)
        if c.kp_loss == "focal":
            loss_kp = focal_heatmap_loss(heatmap_logits, heatmap_gt, c.focal_alpha, c.focal_beta)
            total = loss_seg + c.kp_focal_weight * loss_kp
        else:
            loss_kp = heatmap_loss_fn(torch.sigmoid(heatmap_logits), heatmap_gt, c.kp_heatmap_pos_weight)
            total = loss_seg + c.kp_heatmap_weight * loss_kp

        logs = {"loss_seg": loss_seg.item(), "loss_kp_heatmap": loss_kp.item(),
                "loss_presence": 0.0, "loss_false_end": 0.0}

        if presence_logits is not None and kp_valid is not None:
            loss_pres = F.binary_cross_entropy_with_logits(presence_logits.float(), kp_valid.float())
            total = total + c.presence_weight * loss_pres
            logs["loss_presence"] = loss_pres.item()

        if c.false_end_weight > 0 and false_end_map is not None:
            loss_fe = false_end_loss(heatmap_logits, false_end_map)
            total = total + c.false_end_weight * loss_fe
            logs["loss_false_end"] = loss_fe.item()

        # ordered visible shaft
        if aux is not None and targets is not None:
            if aux.get("field") is not None:
                l_heat, l_tan = field_losses(aux["field"], targets["centerline_heatmap"], targets["direction"],
                                             targets["direction_weight"], focal_heatmap_loss, c.focal_alpha,
                                             c.focal_beta)
                total = total + c.field_heat_weight * l_heat + c.field_tangent_weight * l_tan
                logs.update(loss_field_heat=l_heat.item(), loss_field_tangent=l_tan.item())
            if aux.get("poly") is not None:
                lp, t_or = polyline_losses(aux["poly"], targets, c)
                total = (total + c.poly_pts_weight * lp["pts"] + c.poly_curve_weight * lp["curve"]
                         + c.poly_break_weight * lp["brk"] + c.poly_end_weight * lp["end"])
                logs.update({f"loss_poly_{k}": v.item() for k, v in lp.items()})
                if poly_reg_scale > 0:
                    l_reg, reg_logs = shape_prior(aux["poly"], t_or, c)
                    total = total + poly_reg_scale * l_reg
                    logs.update(reg_logs)

        return total, logs
