"""Segmentation and keypoint metrics, plus the scores used for model selection."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

KP_NAMES = ("tail", "tip")
PCK_THRESH = (2, 4, 8, 15)              # reference px


def px_scale(cfg) -> float:
    """Factor from pixels at cfg.img_size to reference pixels (cfg.metric_ref_size)."""
    return getattr(cfg, "metric_ref_size", cfg.img_size) / cfg.img_size


@torch.no_grad()
def dice_score(mask_logits, mask_gt, thresh: float = 0.5, eps: float = 1e-6) -> float:
    pred = (torch.sigmoid(mask_logits) > thresh).float()
    intersection = (pred * mask_gt).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + mask_gt.sum(dim=(1, 2, 3))
    return ((2 * intersection + eps) / (union + eps)).mean().item()


PRESENCE_SOURCES = ("heatmap", "head", "head_and_peak", "polyline")


def _presence_source(cfg) -> str:
    src = getattr(cfg, "presence_source", "heatmap") if cfg is not None else "heatmap"
    if src not in PRESENCE_SOURCES:
        raise ValueError(f"presence_source must be one of {PRESENCE_SOURCES}, got {src!r}")
    return src


def eval_presence_logits(cfg, presence_logits):
    """The visibility logits to decode with, or None to use the heatmap peak (cfg.presence_source)."""
    if presence_logits is None or _presence_source(cfg) in ("heatmap", "polyline"):
        return None
    return presence_logits


def eval_peak_thresh(cfg):
    """Per-keypoint (tail, tip) heatmap-peak thresholds that must ALSO be met, or None."""
    return list(cfg.peak_thresh) if _presence_source(cfg) == "head_and_peak" else None


@torch.no_grad()
def decode_heatmap(heatmap_logits, presence_thresh: float = 0.5, presence_logits=None, peak_thresh=None):
    """
    Argmax decode -> (coords [B,K,2] px at heatmap resolution, presence [B,K], peak [B,K]).
    presence = sigmoid(presence_logits) > thresh when visibility logits are given, else
    heatmap peak > thresh. With peak_thresh ([K] per keypoint) the heatmap peak must also
    exceed it ("head_and_peak").
    """
    heatmap_pred = torch.sigmoid(heatmap_logits.float())
    B, K, H, W = heatmap_pred.shape
    max_vals, max_idx = heatmap_pred.view(B, K, -1).max(dim=2)
    ys = (max_idx // W).float()
    xs = (max_idx % W).float()
    coords = torch.stack([xs, ys], dim=2)
    if presence_logits is not None:
        presence = (torch.sigmoid(presence_logits.float()) > presence_thresh).float()
    else:
        presence = (max_vals > presence_thresh).float()
    if peak_thresh is not None:
        pt = torch.as_tensor(peak_thresh, dtype=max_vals.dtype, device=max_vals.device)
        presence = presence * (max_vals > pt).float()
    return coords, presence, max_vals


def _per_kp_errors(coords, kp_gt, img_size):
    gt = kp_gt.view(-1, 2, 2)
    return ((coords / img_size - gt) * img_size).pow(2).sum(dim=2).sqrt()  # [B,2] px


@torch.no_grad()
def keypoint_metrics(heatmap_logits, kp_gt, kp_valid_gt, img_size: int, presence_thresh: float = 0.5,
                     presence_logits=None, peak_thresh=None, scale: float = 1.0):
    """scale converts pixel errors to reference pixels (see px_scale)."""
    coords, presence, _ = decode_heatmap(heatmap_logits, presence_thresh, presence_logits, peak_thresh)
    presence_acc = (presence == kp_valid_gt).float().mean().item()
    both_visible = presence * kp_valid_gt
    err = _per_kp_errors(coords, kp_gt, img_size) * scale
    n = both_visible.sum().item()
    mean_px_err = (err * both_visible).sum().item() / n if n > 0 else float("nan")
    return {"presence_acc": presence_acc, "mean_px_err": mean_px_err}


@torch.no_grad()
def keypoint_metrics_per_kp(heatmap_logits, kp_gt, kp_valid_gt, img_size: int, presence_thresh: float = 0.5,
                            presence_logits=None, peak_thresh=None, scale: float = 1.0):
    coords, presence, _ = decode_heatmap(heatmap_logits, presence_thresh, presence_logits, peak_thresh)
    both_visible = presence * kp_valid_gt
    err = _per_kp_errors(coords, kp_gt, img_size) * scale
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


def per_sample_px_err(coords_i, presence_i, kp_gt_i, kp_valid_gt_i, img_size: int, scale: float = 1.0) -> float:
    """Mean pixel error (reference px with scale) for one sample; NaN if no keypoint is both predicted and visible."""
    both = presence_i * kp_valid_gt_i
    if both.sum() == 0:
        return float("nan")
    err = ((coords_i / img_size - kp_gt_i.view(2, 2)) * img_size).pow(2).sum(dim=1).sqrt() * scale
    return (err * both).sum().item() / both.sum().item()


# ---- endpoint identity / visibility (flip) metrics ------------------------------
# gt_visible codes per sample: 0 none, 1 tail only, 2 tip only, 3 both
GT_VIS_CODES = {0: "none", 1: "tail_only", 2: "tip_only", 3: "both"}


def endpoint_errors(coords, presence, kp_gt, kp_valid_gt, img_size: int, near_px: float = 15.0,
                    scale: float = 1.0, kp_tol=(6.0, 4.0)) -> dict:
    """
    Per-sample outcomes for the tail / tip predictions (argmax + presence threshold).

    Args:
        coords [B,2,2] predicted (x, y) px, presence [B,2] (1 = predicted visible),
        kp_gt [B,4] normalized GT, kp_valid_gt [B,2].
    Returns dict of [B] float arrays (1 / 0, nan where undefined):
        flip            both GT visible and both predicted: swapping the two predictions
                        would fit the GT better (a 180 deg identity flip)
        <kp>_on_other   <kp> predicted and the other endpoint visible: the prediction sits
                        within near_px of the OTHER endpoint (and closer to it than to its own
                        GT, or its own GT is hidden), e.g. the tip placed on the visible tail
        identity_error  flip or either *_on_other
        <kp>_false      <kp> hidden in GT but predicted
        <kp>_miss       <kp> visible in GT but not predicted
        <kp>_err_px     distance to its own GT (both visible and predicted)
        <kp>_loc_err_px distance of the heatmap argmax to its own GT for every GT-visible
                        keypoint, whatever the visibility decision (localization only)
        <kp>_tp / _fp / _fn   correct-keypoint counts with radius kp_tol (tail, tip):
                        tp = visible, predicted and within the radius; fp = predicted but
                        hidden or outside the radius; fn = visible but not predicted or
                        outside the radius (a far prediction is both fp and fn)
        gt_visible      0 none, 1 tail only, 2 tip only, 3 both
    Distances, near_px and kp_tol are in reference pixels: pixels at img_size times scale.
    """
    c = coords.detach().float().cpu().numpy()
    p = presence.detach().cpu().numpy() > 0
    g = kp_gt.detach().float().view(-1, 2, 2).cpu().numpy() * img_size
    v = kp_valid_gt.detach().cpu().numpy() > 0
    d = np.linalg.norm(c[:, :, None, :] - g[:, None, :, :], axis=-1) * scale   # [B, pred k, gt j], ref px
    nan = np.nan
    out = {"gt_visible": (v[:, 0] * 1 + v[:, 1] * 2).astype(float)}
    swap = d[:, 0, 1] + d[:, 1, 0] < d[:, 0, 0] + d[:, 1, 1]
    out["flip"] = np.where(v.all(1) & p.all(1), swap, nan)
    for k, name in enumerate(KP_NAMES):
        o = 1 - k
        out[f"{name}_err_px"] = np.where(v[:, k] & p[:, k], d[:, k, k], nan)
        out[f"{name}_loc_err_px"] = np.where(v[:, k], d[:, k, k], nan)        # ignores the visibility decision
        out[f"{name}_miss"] = np.where(v[:, k], ~p[:, k], nan)
        out[f"{name}_false"] = np.where(~v[:, k], p[:, k], nan)
        near_other = (d[:, k, o] <= near_px) & (~v[:, k] | (d[:, k, o] < d[:, k, k]))
        out[f"{name}_on_other"] = np.where(p[:, k] & v[:, o], near_other, nan)
        close = d[:, k, k] <= kp_tol[k]
        out[f"{name}_tp"] = (v[:, k] & p[:, k] & close).astype(float)
        out[f"{name}_fp"] = (p[:, k] & (~v[:, k] | ~close)).astype(float)
        out[f"{name}_fn"] = (v[:, k] & (~p[:, k] | ~close)).astype(float)
    parts = [out["flip"], out["tail_on_other"], out["tip_on_other"]]
    defined = np.any([~np.isnan(x) for x in parts], axis=0)
    hit = np.any([np.nan_to_num(x) > 0 for x in parts], axis=0)
    out["identity_error"] = np.where(defined, hit, nan)
    return out


def _nanstat(fn, x) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(fn(x)) if len(x) else float("nan")


class EndpointStats:
    """Accumulates endpoint_errors over a dataset; compute() gives dataset-level rates."""

    def __init__(self, img_size: int, presence_thresh: float = 0.5, near_px: float = 15.0, peak_thresh=None,
                 scale: float = 1.0, kp_tol=(6.0, 4.0)):
        self.img_size, self.presence_thresh, self.near_px = img_size, presence_thresh, near_px
        self.peak_thresh, self.scale, self.kp_tol = peak_thresh, scale, tuple(kp_tol)
        self.parts: dict[str, list] = {}

    def add(self, errors: dict) -> None:
        """Add per-sample arrays from endpoint_errors (e.g. after a temporal visibility decision)."""
        for k, x in errors.items():
            self.parts.setdefault(k, []).append(np.asarray(x))

    @torch.no_grad()
    def update(self, heatmap_logits, kp_gt, kp_valid_gt, presence_logits=None) -> dict:
        coords, presence, _ = decode_heatmap(heatmap_logits, self.presence_thresh, presence_logits, self.peak_thresh)
        e = endpoint_errors(coords, presence, kp_gt, kp_valid_gt, self.img_size, self.near_px,
                            self.scale, self.kp_tol)
        for k, x in e.items():
            self.parts.setdefault(k, []).append(x)
        return e

    def compute(self) -> dict:
        if not self.parts:
            return {}
        a = {k: np.concatenate(x) for k, x in self.parts.items()}
        vis = a["gt_visible"]
        out = {
            "n_frames": int(len(vis)),
            "flip_rate": _nanstat(np.mean, a["flip"]),
            "identity_error_rate": _nanstat(np.mean, a["identity_error"]),
        }
        for name, single in (("tail", 1), ("tip", 2)):
            out[f"{name}_on_other_rate"] = _nanstat(np.mean, a[f"{name}_on_other"])
            out[f"{name}_false_rate"] = _nanstat(np.mean, a[f"{name}_false"])
            out[f"{name}_miss_rate"] = _nanstat(np.mean, a[f"{name}_miss"])
            for grp, m in (("both", vis == 3), ("single", vis == single)):
                out[f"{name}_px_err_{grp}"] = _nanstat(np.mean, a[f"{name}_err_px"][m])
                out[f"{name}_px_err_{grp}_med"] = _nanstat(np.median, a[f"{name}_err_px"][m])
        # correct keypoints: PCK over GT-visible keypoints (a miss counts as wrong), and
        # precision / recall / F1 within kp_tol
        f1s = []
        for k, name in enumerate(KP_NAMES):
            visible = ~np.isnan(a[f"{name}_miss"])
            err = a[f"{name}_err_px"][visible]
            loc = a[f"{name}_loc_err_px"][visible]
            for t in PCK_THRESH:
                out[f"{name}_pck@{t}"] = float(np.mean(np.nan_to_num(err, nan=np.inf) <= t)) if visible.any() else float("nan")
                # localization only: as if the visibility decision were always right
                out[f"{name}_pck_loc@{t}"] = float(np.mean(loc <= t)) if visible.any() else float("nan")
            out[f"{name}_loc_err_med"] = _nanstat(np.median, loc)
            tp, fp, fn = (a[f"{name}_{x}"].sum() for x in ("tp", "fp", "fn"))
            prec = tp / (tp + fp) if tp + fp else float("nan")
            rec = tp / (tp + fn) if tp + fn else float("nan")
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            out.update({f"{name}_precision": float(prec), f"{name}_recall": float(rec), f"{name}_f1": float(f1),
                        f"{name}_tol_px": self.kp_tol[k]})
            f1s.append(f1)
        out["kp_f1_mean"] = float(np.mean(f1s))
        # the hard case: exactly one endpoint visible
        single = (vis == 1) | (vis == 2)
        out["n_single_endpoint"] = int(single.sum())
        out["identity_error_rate_single"] = _nanstat(np.mean, a["identity_error"][single])
        return out


# ---- mask metrics for a thin structure ---------------------------------------------
def _dilate(x, r: int):
    return F.max_pool2d(x, 2 * r + 1, 1, r) if r > 0 else x


def _erode(x):
    return -F.max_pool2d(-x, 3, 1, 1)


def morph_skeleton(x, iters: int):
    """
    Morphological skeleton of binary maps [B,1,H,W] by iterated erosion / opening (the
    soft-skeleton of clDice, Shit et al. CVPR 2021, applied to binary masks).
    """
    opened = lambda z: _dilate(_erode(z), 1)
    skel = F.relu(x - opened(x))
    for _ in range(iters):
        x = _erode(x)
        delta = F.relu(x - opened(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


@torch.no_grad()
def mask_metrics(mask_logits, mask_gt, tol_px: int = 1, skel_iters: int = 10, thresh: float = 0.5) -> dict:
    """
    Per-sample mask metrics ([B] numpy, nan where undefined):
        dice, precision, recall
        dice_tol        Dice with a tol_px boundary tolerance: a predicted pixel counts if it is
                        within tol_px of the GT, a GT pixel if within tol_px of the prediction
                        (a 6-px-wide needle loses ~0.1 Dice to a 1-px offset alone)
        cl_recall       share of the GT centerline (skeleton) covered by the prediction
        cl_precision    share of the predicted centerline inside the GT
        cl_dice         harmonic mean of the two (clDice)
    """
    p = (torch.sigmoid(mask_logits.float()) > thresh).float()
    g = (mask_gt.float() > 0.5).float()
    s = lambda z: z.sum((1, 2, 3))
    ps, gs, tp = s(p), s(g), s(p * g)
    nan = torch.full_like(ps, float("nan"))
    prec = torch.where(ps > 0, tp / ps.clamp_min(1), nan)
    rec = torch.where(gs > 0, tp / gs.clamp_min(1), nan)
    dice = torch.where(ps + gs > 0, 2 * tp / (ps + gs).clamp_min(1), nan)
    prec_t = s(p * _dilate(g, tol_px)) / ps.clamp_min(1)
    rec_t = s(g * _dilate(p, tol_px)) / gs.clamp_min(1)
    dice_t = torch.where((ps > 0) & (gs > 0), 2 * prec_t * rec_t / (prec_t + rec_t).clamp_min(1e-6), nan)
    sg, sp = morph_skeleton(g, skel_iters), morph_skeleton(p, skel_iters)
    cl_rec = torch.where(s(sg) > 0, s(sg * p) / s(sg).clamp_min(1e-6), nan)
    cl_prec = torch.where(s(sp) > 0, s(sp * g) / s(sp).clamp_min(1e-6), nan)
    cl_dice = 2 * cl_prec * cl_rec / (cl_prec + cl_rec).clamp_min(1e-6)
    out = {"dice": dice, "precision": prec, "recall": rec, "dice_tol": dice_t,
           "cl_recall": cl_rec, "cl_precision": cl_prec, "cl_dice": cl_dice}
    return {k: v.cpu().numpy() for k, v in out.items()}


class MaskStats:
    """Accumulates mask_metrics; compute() = per-frame means, keys prefixed with mask_."""

    def __init__(self, img_size: int, ref_size: int = 512):
        r = img_size / ref_size                      # tolerances are 1 ref px / ~10 ref px of erosion
        self.tol_px, self.skel_iters = max(1, round(r)), max(10, round(10 * r))
        self.parts: dict[str, list] = {}

    def update(self, mask_logits, mask_gt) -> dict:
        m = mask_metrics(mask_logits, mask_gt, self.tol_px, self.skel_iters)
        for k, x in m.items():
            self.parts.setdefault(k, []).append(x)
        return m

    def compute(self) -> dict:
        return {f"mask_{k}": _nanstat(np.mean, np.concatenate(x)) for k, x in self.parts.items()}


# ---- scores ------------------------------------------------------------------
def _px_penalty(px_err: float, px_err_target: float) -> float:
    return 0.0 if np.isnan(px_err) else min(px_err / px_err_target, 1.0)


def combined_score(metrics: dict, px_err_target: float = 10.0) -> float:
    """Validation score for checkpoint selection (higher = better)."""
    return metrics["dice"] + 0.5 * metrics["presence_acc"] - 0.5 * _px_penalty(metrics["mean_px_err"], px_err_target)


def selection_score(metrics: dict, cfg) -> float:
    """Checkpoint selection score (higher = better), per cfg.select_score."""
    mode = getattr(cfg, "select_score", "legacy")
    if mode == "legacy":
        return combined_score(metrics, cfg.px_err_target)
    if mode == "dice_f1":
        return metrics["dice"] + metrics.get("kp_f1_mean", 0.0)
    if mode == "dice_f1_poly":
        t = cfg.poly_tol_px[0]
        return metrics["dice"] + metrics.get("kp_f1_mean", 0.0) + metrics.get(f"poly_curve_f1@{t:g}", 0.0)
    raise ValueError(f"select_score must be 'legacy', 'dice_f1' or 'dice_f1_poly', got {mode!r}")


def eval_composite_score(dice: float, px_err: float, px_err_target: float = 10.0) -> float:
    """Per-sample score for best/worst ranking (higher = better)."""
    return dice - _px_penalty(px_err, px_err_target)
