"""
Ordered visible-shaft polyline: losses, shape priors (ablation), decoders and per-frame metrics.
See docs/ordered_shaft/README.md for the design.

Three ways to get an ordered shaft (K points, breaks, end types) from a model:
  native polyline head (PolylineHead output)                     -> "poly_*" columns
  decode_fields: shaft fields (centerline heat + tangent)        -> "poly_*" columns (arm E1)
  decode_mask_heatmaps: predicted mask + tail / tip heatmaps,    -> "post_*" columns (every model,
      decoded with the same pipeline that built the GT centerlines     the baseline included)

Conventions: points are (x, y) in input pixels (img_size), ordered tail side -> tip side. The
targets come from NeedleDataset (polyline_points > 0): poly_points [B,K,2], poly_breaks [B,K-1],
poly_ends [B,2] (0 endpoint / 1 occluded / 2 border), poly_valid [B], poly_oriented [B],
poly_dense [B,M,2], poly_dense_piece [B,M].

Frames with no labelled tail or tip (poly_oriented = 0) have no known order: every term is
computed against the GT order that fits the final predicted points better (GT reversed: points
and breaks flipped, end types swapped).
"""

from __future__ import annotations

import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from .skeleton import arclen, point_at

POLY_TARGET_KEYS = ("poly_points", "poly_breaks", "poly_ends", "poly_valid", "poly_oriented", "poly_dense",
                    "poly_dense_piece")
POLY_REGS = ("none", "convex", "ellipse", "ellipse_strict", "convex_ellipse")


# ---- geometry (torch) -------------------------------------------------------------------------------
def point_to_segments(q: torch.Tensor, a: torch.Tensor, b: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Distance of each point q [B,N,2] to the nearest segment a -> b ([B,S,2]) with ok [B,S]; [B,N]."""
    ab = b - a
    t = ((q[:, :, None] - a[:, None]) * ab[:, None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)[:, None]
    c = a[:, None] + t.clamp(0, 1)[..., None] * ab[:, None]
    d = (q[:, :, None] - c).pow(2).sum(-1).add(1e-9).sqrt()                # [B,N,S]
    return d.masked_fill(~ok[:, None], float("inf")).amin(-1)


def huber(x: torch.Tensor, delta: float) -> torch.Tensor:
    return F.huber_loss(x, torch.zeros_like(x), reduction="none", delta=delta)


def _orient(t: dict, final_pts: torch.Tensor, delta: float) -> dict:
    """GT with the order of unoriented frames chosen to fit final_pts best."""
    G, Gr = t["poly_points"], t["poly_points"].flip(1)
    e = huber((final_pts - G).norm(dim=-1), delta).mean(-1)
    er = huber((final_pts - Gr).norm(dim=-1), delta).mean(-1)
    rev = ((t["poly_oriented"] < 0.5) & (er < e)).detach()
    r2, r1 = rev[:, None, None], rev[:, None]
    return {**t, "poly_points": torch.where(r2, Gr, G),
            "poly_breaks": torch.where(r1, t["poly_breaks"].flip(1), t["poly_breaks"]),
            "poly_ends": torch.where(r1, t["poly_ends"].flip(1), t["poly_ends"])}


# ---- supervised losses ------------------------------------------------------------------------------
def polyline_losses(poly: dict, t: dict, cfg) -> tuple[dict, dict]:
    """
    -> (losses, oriented GT). losses (float32 scalars, means over frames with a visible needle):
        pts    Huber distance (px) of every ordered point to its GT point, averaged over the stages
        curve  two-way point-to-polyline distance (px): predicted points to the GT polyline, dense GT
               points to the predicted polyline (segments where GT has no break); averaged over stages
        brk    BCE of the break logits
        end    cross-entropy of the two end types
    """
    v = t["poly_valid"] > 0.5
    stages = [p.float() for p in poly["points"]]
    zero = stages[-1].new_zeros(())
    if not v.any():
        return {"pts": zero, "curve": zero, "brk": zero, "end": zero}, t
    t = _orient(t, stages[-1].detach(), cfg.poly_huber_px)
    G, Bk = t["poly_points"], t["poly_breaks"]
    D, Dp = t["poly_dense"], t["poly_dense_piece"]
    gt_seg = (Dp[:, :-1] == Dp[:, 1:]) & (Dp[:, :-1] >= 0)
    dense_ok = Dp >= 0
    pred_seg = Bk < 0.5
    l_pts, l_curve = [], []
    for P in stages:
        l_pts.append(huber((P - G).norm(dim=-1), cfg.poly_huber_px).mean(-1)[v].mean())
        p2g = huber(point_to_segments(P, D[:, :-1], D[:, 1:], gt_seg), cfg.poly_huber_px).mean(-1)
        g2p = huber(point_to_segments(D, P[:, :-1], P[:, 1:], pred_seg), cfg.poly_huber_px)
        g2p = (g2p * dense_ok).sum(-1) / dense_ok.sum(-1).clamp_min(1)
        l_curve.append((0.5 * (p2g + g2p))[v].mean())
    pw = torch.tensor(cfg.poly_break_pos_weight, device=G.device)
    brk = F.binary_cross_entropy_with_logits(poly["breaks"].float(), Bk, pos_weight=pw, reduction="none").mean(-1)
    end = F.cross_entropy(poly["ends"].float().reshape(-1, 3), t["poly_ends"].reshape(-1), reduction="none")
    end = end.view(-1, 2).mean(-1)
    return {"pts": torch.stack(l_pts).mean(), "curve": torch.stack(l_curve).mean(),
            "brk": brk[v].mean(), "end": end[v].mean()}, t


def field_losses(field: torch.Tensor, heat_gt: torch.Tensor, dir_gt: torch.Tensor, dir_w: torch.Tensor,
                 focal, alpha: float, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(focal loss of the centerline heat, mean 1 - cos of the tangent on direction_weight pixels)."""
    l_heat = focal(field[:, :1], heat_gt, alpha, beta)
    tan = F.normalize(field[:, 1:].float(), dim=1)
    w = dir_w.float()
    l_tan = ((1 - (tan * dir_gt.float()).sum(1, keepdim=True)) * w).sum() / w.sum().clamp_min(1)
    return l_heat, l_tan


# ---- shape priors (ablation) ---------------------------------------------------------------------------
def _turn_sines(P: torch.Tensor, min_len: float = 1.0):
    """sin of the turn at each inner point ([B,K-2]) and whether both adjacent steps are >= min_len px.
    Steps across a gap count: points on one convex arc stay convex with the gap chord."""
    d = P[:, 1:] - P[:, :-1]
    n = d.norm(dim=-1)
    u = d / n.clamp_min(1e-6)[..., None]
    z = u[:, :-1, 0] * u[:, 1:, 1] - u[:, :-1, 1] * u[:, 1:, 0]
    return z, (n[:, :-1] >= min_len) & (n[:, 1:] >= min_len)


def _total_turn_deg(P: torch.Tensor) -> torch.Tensor:
    d = P[:, 1:] - P[:, :-1]
    ok = d.norm(dim=-1) >= 1.0
    a = torch.atan2(d[:, :-1, 0] * d[:, 1:, 1] - d[:, :-1, 1] * d[:, 1:, 0], (d[:, :-1] * d[:, 1:]).sum(-1))
    return (a.abs() * (ok[:, :-1] & ok[:, 1:])).sum(-1) * 180 / math.pi


def convexity_prior(P: torch.Tensor, G: torch.Tensor, valid: torch.Tensor, margin_deg: float):
    """
    The image of a circular arc is a conic arc, which has no inflection point: all turns of the
    ordered points share one sign. Hinge on turns against the majority sign of the prediction
    (detached), beyond a margin; only on frames whose GT points are themselves convex.
    Returns (loss, number of frames used).
    """
    m = math.sin(math.radians(margin_deg))
    z, ok = _turn_sines(P)
    zg, okg = _turn_sines(G)
    sg = torch.sign((zg * okg).sum(1, keepdim=True))
    gt_convex = ((F.relu(-sg * zg - m) * okg).sum(1) == 0)
    s = torch.sign((z.detach() * ok).sum(1, keepdim=True))
    use = valid & gt_convex & (ok.sum(1) > 0) & (s[:, 0] != 0)
    if not use.any():
        return P.new_zeros(()), 0
    viol = (F.relu(-s * z - m) * ok).sum(1) / ok.sum(1).clamp_min(1)
    return viol[use].mean(), int(use.sum())


# ---- ellipse fit (Fitzgibbon direct least squares, Halir & Flusser; batched, differentiable, float64) ----
# Core: weighted, batched, differentiable Fitzgibbon fit
# --------------------------------------------------------------------------- #
def fit_ellipse_weighted(xy, w, eps=1e-9, jitter=1e-8):
    """
    Weighted direct least-squares ellipse fit.

    Args:
        xy: [B, N, 2] point coordinates (any units, e.g. pixels).
        w:  [B, N] non-negative weights (e.g. soft mask probabilities).

    Returns:
        conic: [B, 6] coefficients (A, B, C, D, E, F) of
               A x^2 + B xy + C y^2 + D x + E y + F = 0 in *normalized* coords,
               scaled so that 4AC - B^2 = 1.
        center: [B, 2] normalization centre (pixel units).
        scale:  [B] normalization scale (pixel units per normalized unit).
        cost:  [B] weighted algebraic residual (the generalized eigenvalue).

    To evaluate the conic at pixel coords p, use (p - center) / scale.
    Everything runs in float64; pass float64 inputs.
    """
    B_, N, _ = xy.shape
    wsum = w.sum(1, keepdim=True).clamp_min(eps)                        # [B,1]
    wn = w / wsum                                                       # weights sum to 1

    # Hartley-style normalization: weighted centroid, unit RMS distance.
    center = (wn.unsqueeze(-1) * xy).sum(1)                             # [B,2]
    d = xy - center.unsqueeze(1)
    scale = ((wn * (d ** 2).sum(-1)).sum(1)).clamp_min(eps).sqrt()      # [B]
    p = d / scale.view(-1, 1, 1)
    x, y = p[..., 0], p[..., 1]

    # Design matrices: quadratic part D1 = [x^2, xy, y^2], linear part D2 = [x, y, 1]
    D1 = torch.stack([x * x, x * y, y * y], -1)                         # [B,N,3]
    D2 = torch.stack([x, y, torch.ones_like(x)], -1)                    # [B,N,3]
    WD1 = wn.unsqueeze(-1) * D1
    WD2 = wn.unsqueeze(-1) * D2
    S1 = WD1.transpose(1, 2) @ D1                                       # [B,3,3]
    S2 = WD1.transpose(1, 2) @ D2
    S3 = WD2.transpose(1, 2) @ D2

    I3 = torch.eye(3, dtype=xy.dtype, device=xy.device)
    S3 = S3 + jitter * I3

    # Halir & Flusser: eliminate the linear part. T maps (A,B,C) -> (D,E,F).
    T = -torch.linalg.solve(S3, S2.transpose(1, 2))                     # [B,3,3]
    M = S1 + S2 @ T                                                     # Schur complement, SPD
    M = 0.5 * (M + M.transpose(1, 2)) + jitter * I3

    # Solve M a1 = lambda * C1 a1 with C1 encoding 4AC - B^2.
    # With M = L L^T and b = L^T a1:  (L^-1 C1 L^-T) b = (1/lambda) b, symmetric.
    # By Sylvester's law of inertia it has exactly one positive eigenvalue,
    # which is the ellipse solution (Fitzgibbon et al., Thm. 1).
    C1 = torch.tensor([[0., 0., 2.], [0., -1., 0.], [2., 0., 0.]],
                      dtype=xy.dtype, device=xy.device)
    L = torch.linalg.cholesky(M)
    LinvC = torch.linalg.solve_triangular(L, C1.expand(B_, 3, 3), upper=False)
    K = torch.linalg.solve_triangular(L, LinvC.transpose(1, 2), upper=False)  # L^-1 C1 L^-T
    K = 0.5 * (K + K.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(K)                                 # ascending
    mu = evals[:, -1].clamp_min(eps)                                    # unique positive one
    b = evecs[:, :, -1]
    a1 = torch.linalg.solve_triangular(L.transpose(1, 2), b.unsqueeze(-1), upper=True).squeeze(-1)
    a1 = a1 / mu.sqrt().unsqueeze(-1)                                   # enforce 4AC - B^2 = 1
    a2 = (T @ a1.unsqueeze(-1)).squeeze(-1)

    conic = torch.cat([a1, a2], -1)                                     # [B,6]
    cost = 1.0 / mu                                                     # = a^T S a
    return conic, center, scale, cost


def sampson_sq_dist(conic, center, scale, xy, eps=1e-12):
    """
    Squared Sampson distance (first-order approximation of squared Euclidean
    distance to the conic), in pixel^2.

    Args:
        conic, center, scale: outputs of fit_ellipse_weighted.
        xy: [B, N, 2] query points in pixel units.

    Returns:
        [B, N] squared distances in pixel^2.
    """
    p = (xy - center.unsqueeze(1)) / scale.view(-1, 1, 1)
    x, y = p[..., 0], p[..., 1]
    A, B, C, D, E, F_ = [conic[:, i:i + 1] for i in range(6)]
    f = A * x * x + B * x * y + C * y * y + D * x + E * y + F_
    gx = 2 * A * x + B * y + D
    gy = B * x + 2 * C * y + E
    d2 = f * f / (gx * gx + gy * gy + eps)                              # normalized units^2
    return d2 * (scale.view(-1, 1) ** 2)                                # pixel^2


# --------------------------------------------------------------------------- #


def ellipse_prior(P: torch.Tensor, G: torch.Tensor, breaks: torch.Tensor, valid: torch.Tensor, cfg,
                  strict: bool = False):
    """
    Sampson distance (px) of the predicted points to the ellipse fitted to them (all pieces
    jointly, fit_ellipse_weighted).
      relaxed (default): loss = Huber(max(0, d - tau)), tau = max(poly_ell_tau_px, GT residual + margin),
          only on frames whose GT points fit an ellipse within poly_ell_gt_max_resid_px AND whose
          visible arc constrains a fit (turns >= poly_ell_min_turn_deg, or >= 2 pieces spanning
          >= poly_ell_min_chord_px). The prior then acts only where the prediction is less elliptical
          than the label.
      strict: Huber(d), every frame with a visible needle and >= 5 deg of turning (numerics only).
    Returns (loss, number of frames used).
    """
    zero = P.new_zeros(()).float()
    dev = P.device
    no_amp = torch.autocast("cuda", enabled=False) if dev.type == "cuda" else contextlib.nullcontext()
    with no_amp:
        P64, G64 = P.double(), G.double()
        w = torch.ones(P.shape[:2], dtype=torch.float64, device=dev)
        turn = _total_turn_deg(G64)
        try:
            if strict:
                use = valid & (turn >= 5.0)
                tau = torch.zeros(P.shape[0], dtype=torch.float64, device=dev)
            else:
                cg, ceg, scg, _ = fit_ellipse_weighted(G64, w)
                rg = (sampson_sq_dist(cg, ceg, scg, G64) + 1e-12).sqrt().median(1).values
                chord = (G64[:, -1] - G64[:, 0]).norm(dim=-1)
                multi = breaks.sum(1) >= 1
                shape_ok = (turn >= cfg.poly_ell_min_turn_deg) | (multi & (chord >= cfg.poly_ell_min_chord_px))
                use = valid & torch.isfinite(rg) & (rg <= cfg.poly_ell_gt_max_resid_px) & shape_ok
                tau = (rg + cfg.poly_ell_margin_px).clamp_min(cfg.poly_ell_tau_px)
            idx = use.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                return zero, 0
            c, ce, sc, _ = fit_ellipse_weighted(P64[idx], w[idx])
            d = (sampson_sq_dist(c, ce, sc, P64[idx]) + 1e-6).sqrt()
        except RuntimeError:                         # Cholesky of a degenerate scatter matrix
            return zero, 0
        per = huber(F.relu(d - tau[idx, None]), cfg.poly_huber_px).mean(1)
        fin = torch.isfinite(per)
        if not fin.any():
            return zero, 0
        return per[fin].mean().float(), int(fin.sum())


def shape_prior(poly: dict, t: dict, cfg) -> tuple[torch.Tensor, dict]:
    """cfg.poly_reg on the final points (t = oriented GT from polyline_losses). -> (weighted loss, logs)."""
    mode = cfg.poly_reg
    if mode not in POLY_REGS:
        raise ValueError(f"poly_reg must be one of {POLY_REGS}, got {mode!r}")
    P = poly["points"][-1].float()
    v = t["poly_valid"] > 0.5
    total, logs = P.new_zeros(()), {}
    if mode in ("convex", "convex_ellipse"):
        l, n = convexity_prior(P, t["poly_points"], v, cfg.poly_convex_margin_deg)
        total = total + cfg.poly_reg_convex_weight * l
        logs.update(reg_convex=l.item(), reg_convex_n=n)
    if mode in ("ellipse", "ellipse_strict", "convex_ellipse"):
        l, n = ellipse_prior(P, t["poly_points"], t["poly_breaks"], v, cfg, strict=mode == "ellipse_strict")
        total = total + cfg.poly_reg_ellipse_weight * l
        logs.update(reg_ellipse=l.item(), reg_ellipse_n=n)
    return total, logs


def poly_reg_scale(epoch: int, cfg) -> float:
    """0 before poly_reg_start_epoch, then a linear ramp to 1 over poly_reg_ramp_epochs (0 if poly_reg = none)."""
    if cfg.poly_reg == "none" or epoch < cfg.poly_reg_start_epoch:
        return 0.0
    return min(1.0, (epoch - cfg.poly_reg_start_epoch + 1) / max(cfg.poly_reg_ramp_epochs, 1))


# ---- per-frame metrics (numpy) ------------------------------------------------------------------------
def _np_seg_dist(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0:
        return np.full(len(q), np.inf)
    ab = b - a
    t = np.clip(((q[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9)[None], 0, 1)
    return np.linalg.norm(q[:, None] - (a[None] + t[..., None] * ab[None]), axis=-1).min(1)


def _densify(a: np.ndarray, b: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Points every ~step px along the segments a -> b (ends included)."""
    out = []
    for p, q in zip(a, b):
        n = max(2, int(np.ceil(np.linalg.norm(q - p) / step)) + 1)
        out.append(p + np.linspace(0, 1, n)[:, None] * (q - p))
    return np.concatenate(out) if out else np.zeros((0, 2))


def _gaps(P: np.ndarray, brk: np.ndarray) -> np.ndarray:
    k = np.nonzero(brk)[0]
    return 0.5 * (P[k] + P[k + 1])


def decode_breaks(brk_logit: np.ndarray, thresh: float = 0.0, merge_adjacent: bool = True) -> np.ndarray:
    """
    Break flags [K-1] bool from the break logits. A break fires above thresh (logit). With
    merge_adjacent, a run of consecutive breaks keeps only its strongest one: GT pieces always have
    both ends as points (>= 2 points each), so two GT breaks are never adjacent, while the head,
    trained with pos_weight > 1, tends to fire on both segments next to a gap.
    """
    brk_logit = np.asarray(brk_logit, dtype=float)
    on = brk_logit > thresh
    if not merge_adjacent:
        return on
    out, k, n = np.zeros_like(on), 0, len(on)
    while k < n:
        if not on[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and on[j + 1]:
            j += 1
        out[k + int(np.argmax(brk_logit[k:j + 1]))] = True
        k = j + 1
    return out


def frame_metrics(P, brk_logit, end_logit, G, Gb, Ge, D, Dp, oriented: bool, tols, break_tol: float,
                  scale: float = 1.0, break_thresh: float = 0.0, break_merge: bool = True,
                  curv_near_px: float = 10.0) -> dict:
    """
    One frame, numpy, px at img_size in; px at the reference size out (times scale).
      P [K,2], brk_logit [K-1], end_logit [2,3]; GT: G [K,2], Gb [K-1], Ge [2], D [M,2], Dp [M].
      Breaks are decoded with decode_breaks(brk_logit, break_thresh, break_merge).
    Keys:
      curve_prec@t / curve_rec@t / curve_f1@t   share of the predicted polyline (segments without a
                     predicted break, sampled every px) within t of the GT polyline / of the dense GT
                     within t of the predicted polyline (t in tols, reference px)
      chamfer_px     mean of the two mean distances
      fp_len_px      predicted polyline length farther than the largest tol from the GT (amodal leak,
                     thread, background)
      order_flip     oriented frames: the first / last points sit closer to the GT last / first (nan else)
      end0_err_px / endK_err_px   distance of the first / last point to the GT first / last point
                     (oriented frames; for unoriented ones after choosing the better order)
      brk_tp / brk_fp / brk_fn   breaks matched to GT gaps (midpoints within break_tol)
      end0_pred / endK_pred / end0_gt / endK_gt   end types; tail_end_prob / tip_end_prob = P(endpoint)
      n_pieces_gt
      curv_* / turn_* / wiggle_*   medial-axis curvature, see curvature_metrics (near = curv_near_px)
    """
    P, D, G = P * scale, D * scale, G * scale
    pb = decode_breaks(brk_logit, break_thresh, break_merge)
    seg_ok = (Dp[:-1] == Dp[1:]) & (Dp[:-1] >= 0)
    ga, gb = D[:-1][seg_ok], D[1:][seg_ok]
    pa, pbb = P[:-1][~pb], P[1:][~pb]
    pred_dense = _densify(pa, pbb) if len(pa) else P
    gt_dense = _densify(ga, gb) if len(ga) else D[Dp >= 0]
    d_p2g = _np_seg_dist(pred_dense, ga, gb) if len(ga) else np.linalg.norm(
        pred_dense[:, None] - gt_dense[None], axis=-1).min(1)
    d_g2p = _np_seg_dist(gt_dense, pa, pbb) if len(pa) else np.linalg.norm(
        gt_dense[:, None] - P[None], axis=-1).min(1)
    out = {"chamfer_px": 0.5 * (d_p2g.mean() + d_g2p.mean()), "fp_len_px": float((d_p2g > max(tols)).sum()),
           "n_pieces_gt": int(Gb.sum() + 1)}
    for t in tols:
        pr, rc = float((d_p2g <= t).mean()), float((d_g2p <= t).mean())
        out.update({f"curve_prec@{t:g}": pr, f"curve_rec@{t:g}": rc,
                    f"curve_f1@{t:g}": 2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0})
    keep = np.linalg.norm(P[0] - G[0]) + np.linalg.norm(P[-1] - G[-1])
    swap = np.linalg.norm(P[0] - G[-1]) + np.linalg.norm(P[-1] - G[0])
    out["order_flip"] = float(swap < keep) if oriented else np.nan
    if not oriented and swap < keep:                 # unknown order: compare with the better one
        G, Gb, Ge = G[::-1], Gb[::-1], Ge[::-1]
    out["end0_err_px"], out["endK_err_px"] = float(np.linalg.norm(P[0] - G[0])), float(np.linalg.norm(P[-1] - G[-1]))
    pg, gg = _gaps(P, pb), _gaps(G, Gb > 0.5)
    tp, used = 0, np.zeros(len(gg), bool)
    for q in pg:
        if len(gg):
            d = np.linalg.norm(gg - q, axis=1)
            d[used] = np.inf
            j = int(np.argmin(d))
            if d[j] <= break_tol:
                used[j], tp = True, tp + 1
    out.update(brk_tp=tp, brk_fp=len(pg) - tp, brk_fn=len(gg) - tp)
    out.update(curvature_metrics(P, pb, G, Gb > 0.5, D, Dp, curv_near_px))
    if end_logit is None:                            # decoded from the fields: no end types
        out.update(end0_pred=-1, endK_pred=-1, end0_gt=int(Ge[0]), endK_gt=int(Ge[1]))
        return out
    pe = np.exp(end_logit - end_logit.max(1, keepdims=True))
    pe = pe / pe.sum(1, keepdims=True)
    out.update(end0_pred=int(pe[0].argmax()), endK_pred=int(pe[1].argmax()), end0_gt=int(Ge[0]), endK_gt=int(Ge[1]),
               tail_end_prob=float(pe[0, 0]), tip_end_prob=float(pe[1, 0]))
    return out


# ---- medial-axis curvature ----------------------------------------------------------------------------
def _pieces(P: np.ndarray, brk: np.ndarray) -> list:
    """Split ordered points at the breaks -> list of [n,2] arrays."""
    cuts = np.nonzero(brk)[0] + 1
    return [q for q in np.split(P, cuts) if len(q)]


def menger(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Curvature (1/px) of the circle through a, b, c ([...,2]); 0 for coincident points."""
    u, v, w = b - a, c - b, c - a
    cross = np.abs(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])
    den = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) * np.linalg.norm(w, axis=-1)
    return np.where(den > 1e-9, 2 * cross / np.maximum(den, 1e-9), 0.0)


def _turns(pieces: list) -> tuple[float, float]:
    """(total turn, wiggle) in degrees over the pieces: total = sum over pieces of |sum of the signed
    turning angles|; wiggle = sum of |turning angles| - total (0 for a curve that bends one way; zig-zag
    and inflections add to it)."""
    total = absum = 0.0
    for q in pieces:
        d = np.diff(q, axis=0)
        d = d[np.linalg.norm(d, axis=1) > 1e-6]
        if len(d) < 2:
            continue
        ang = np.arctan2(d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0], (d[:-1] * d[1:]).sum(1))
        total += abs(ang.sum())
        absum += np.abs(ang).sum()
    return math.degrees(total), math.degrees(absum - total)


def curvature_metrics(P: np.ndarray, pb: np.ndarray, G: np.ndarray, Gb: np.ndarray, D: np.ndarray, Dp: np.ndarray,
                      near_px: float = 10.0) -> dict:
    """
    Medial-axis curvature of the predicted ordered shaft vs the GT (all px at the reference size).
      P [K,2] predicted points, pb [K-1] bool breaks; G [K,2] / Gb [K-1] GT points / breaks (same K
      sampling as the prediction); D [M,2] / Dp [M] dense GT pieces.
    Keys:
      curv_err_sum, curv_n   pointwise curvature: at every interior vertex p_i of a predicted piece that
                     lies within near_px of the GT shaft, |kappa(p_i-1, p_i, p_i+1) - kappa_GT| where
                     kappa_GT is the Menger curvature of the GT piece at the projection of p_i with the
                     same arc lengths to either side (scale-matched); 1/px, summed (mean = sum / n)
      turn_pred_deg, turn_gt_deg, turn_err_deg   total turning of the visible shaft (degrees, sum over
                     pieces) of the prediction / of the GT points, and |difference|
      wiggle_deg, wiggle_gt_deg   excess turning (zig-zag, inflections) of the prediction / of the GT
    """
    pred = _pieces(P, pb)
    turn_p, wig_p = _turns(pred)
    turn_g, wig_g = _turns(_pieces(G, Gb))
    out = {"turn_pred_deg": turn_p, "turn_gt_deg": turn_g, "turn_err_deg": abs(turn_p - turn_g),
           "wiggle_deg": wig_p, "wiggle_gt_deg": wig_g, "curv_err_sum": 0.0, "curv_n": 0}
    gt = [D[Dp == j] for j in np.unique(Dp[Dp >= 0])]
    gt = [(q, arclen(q)) for q in gt if len(q) >= 3]
    if not gt:
        return out
    err = []
    for q in pred:
        for i in range(1, len(q) - 1):
            a, b = np.linalg.norm(q[i] - q[i - 1]), np.linalg.norm(q[i + 1] - q[i])
            if a < 1e-6 or b < 1e-6:
                continue
            best = None                               # (distance, piece, arc length) of the projection
            for g, sg in gt:
                d, t = _project(q[i], g, sg)
                if best is None or d < best[0]:
                    best = (d, g, sg, t)
            d, g, sg, t = best
            if d > near_px or t - a < 0 or t + b > sg[-1]:
                continue
            kg = menger(point_at(g, sg, t - a), point_at(g, sg, t), point_at(g, sg, t + b))
            err.append(abs(float(menger(q[i - 1], q[i], q[i + 1])) - float(kg)))
    out.update(curv_err_sum=float(np.sum(err)), curv_n=len(err))
    return out


def _project(q: np.ndarray, g: np.ndarray, sg: np.ndarray) -> tuple[float, float]:
    """(distance, arc length) of the nearest point of polyline g (sg = arclen(g)) to q."""
    a, v = g[:-1], np.diff(g, axis=0)
    vv = np.maximum((v ** 2).sum(1), 1e-12)
    u = np.clip(((q - a) * v).sum(1) / vv, 0.0, 1.0)
    d = np.linalg.norm(a + u[:, None] * v - q, axis=1)
    j = int(np.argmin(d))
    return float(d[j]), float(sg[j] + u[j] * np.sqrt(vv[j]))


# ---- decoders (numpy) -----------------------------------------------------------------------------------
def _end_logits(types) -> np.ndarray:
    """End types [2] (0 endpoint / 1 occluded / 2 border) -> one-hot logits [2,3] (+-10)."""
    e = np.full((2, 3), -10.0)
    e[[0, 1], list(types)] = 10.0
    return e


def decode_mask_heatmaps(mask: np.ndarray, tail, tip, K: int, smooth_px: int = 2, min_piece_px: float = 4.0,
                         snap_px: float = 12.0, border_px: float = 2.0):
    """
    Ordered shaft from a model's mask and tail / tip predictions: the GT centerline pipeline
    (scripts/sample_centerline_points.py) applied to the predictions. Arm "post" for every model.

      1. fill holes, thin, longest skeleton path per component, box smoothing (smooth_px); pieces
         shorter than min_piece_px dropped, at most K // 2 pieces (the longest)
      2. chain the pieces end to end (longest first, nearest free end)
      3. orient the chain: the predicted tail nearest its start and the predicted tip nearest its end
         (only the keypoints predicted visible; none -> the chain order is arbitrary)
      4. a visible keypoint within snap_px of the chain: cut the chain at its projection and put the
         keypoint itself at that end (like the GT labels)
      5. K points with both ends of every piece (sample_pieces_with_ends); end types: endpoint where
         a keypoint was snapped, border within border_px of the image edge, else occluded

    mask [H,W] bool (px at img_size); tail / tip: (x, y) or None when predicted hidden.
    Returns (points [K,2], break logits [K-1], end logits [2,3]) or None when no piece is found.
    """
    import cv2

    from .skeleton import Chain, chain, fill_holes, longest_paths, sample_pieces_with_ends, skeletonize, smooth
    H, W = mask.shape
    m = fill_holes(mask > 0)
    if m.sum() < 2:
        return None
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    paths = longest_paths(skeletonize(m), lab, list(range(1, n)))
    pieces = [smooth(q, smooth_px) for q in paths.values() if len(q) >= 2]
    pieces = [q for q in pieces if arclen(q)[-1] >= min_piece_px]
    if not pieces:
        return None
    if len(pieces) > K // 2:
        pieces = sorted(pieces, key=lambda q: arclen(q)[-1], reverse=True)[:K // 2]
    ch = chain([q.copy() for q in pieces])
    vis = {k: np.asarray(v, float) for k, v in (("tail", tail), ("tip", tip)) if v is not None}
    a, b = ch[0][0], ch[-1][-1]
    keep = sum(np.linalg.norm(vis[k] - (a if k == "tail" else b)) for k in vis)
    flip = sum(np.linalg.norm(vis[k] - (b if k == "tail" else a)) for k in vis)
    if flip < keep:
        ch = [q[::-1] for q in reversed(ch)]
    C = Chain(ch)
    s_cut, snapped = {"tail": 0.0, "tip": C.total}, {}
    for k, q in vis.items():
        s, d, _ = C.project(q)
        if d <= snap_px:
            s_cut[k], snapped[k] = s, q
    if s_cut["tail"] < s_cut["tip"]:
        cut = C.cut(s_cut["tail"], s_cut["tip"])
        if cut and "tail" in snapped and len(cut[0]) > 1:
            cut[0] = np.vstack([snapped["tail"], cut[0][1:]])
        if cut and "tip" in snapped and len(cut[-1]) > 1:
            cut[-1] = np.vstack([cut[-1][:-1], snapped["tip"]])
    else:                                        # inconsistent keypoints: keep the whole chain
        cut, snapped = ch, {}
    cut = [q for q in cut if len(q) >= 2 and arclen(q)[-1] > 0]
    if not cut:
        return None
    pts, idx = sample_pieces_with_ends(cut, K)

    def end_type(name, q):
        if name in snapped:
            return 0
        on_border = min(q[0], q[1], W - 1 - q[0], H - 1 - q[1]) <= border_px
        return 2 if on_border else 1

    ends = _end_logits((end_type("tail", pts[0]), end_type("tip", pts[-1])))
    return pts, np.where(idx[1:] != idx[:-1], 10.0, -10.0), ends


def decode_fields(field: np.ndarray, K: int, heat_thresh: float = 0.5, min_px: float = 4.0, smooth_px: int = 0):
    """
    Non-learned polyline from the dense fields (arm E1): threshold the centerline heat, take the
    longest skeleton path of every component, box-smooth it along the path (smooth_px half-window, ends
    fixed, as decode_mask_heatmaps and the GT pipeline do; 0 = the raw pixel staircase), chain the pieces end to end (nearest free end, as
    the labels were built), orient the chain so it runs along the predicted tail->tip tangent, and
    sample K points with both ends of every piece. field [3,H,W] logits (heat, tangent x, y).
    Returns (points [K,2], break logits [K-1]) or None when nothing is detected.
    """
    import cv2

    from .skeleton import chain, longest_paths, sample_pieces_with_ends, skeletonize, smooth
    heat = 1 / (1 + np.exp(-field[0]))
    m = (heat > heat_thresh).astype(np.uint8)
    if m.sum() < min_px:
        return None
    n, lab = cv2.connectedComponents(m, connectivity=8)
    paths = longest_paths(skeletonize(m > 0), lab, list(range(1, n)))
    pieces = [smooth(q, smooth_px) if smooth_px > 0 else q for q in paths.values() if len(q) >= 2]
    pieces = [q for q in pieces if np.linalg.norm(np.diff(q, axis=0), axis=1).sum() >= min_px]
    if not pieces:
        return None
    if len(pieces) > K // 2:
        pieces = sorted(pieces, key=len, reverse=True)[:K // 2]
    pieces = chain([q.copy() for q in pieces])
    tan = field[1:] / np.maximum(np.linalg.norm(field[1:], axis=0, keepdims=True), 1e-6)
    score = 0.0
    for q in pieces:
        d = np.diff(q, axis=0)
        xi, yi = q[:-1, 0].astype(int), q[:-1, 1].astype(int)
        score += float((tan[0, yi, xi] * d[:, 0] + tan[1, yi, xi] * d[:, 1]).sum())
    if score < 0:
        pieces = [q[::-1] for q in reversed(pieces)]
    pts, idx = sample_pieces_with_ends(pieces, K)
    return pts, np.where(idx[1:] != idx[:-1], 10.0, -10.0)


def summarize(rows, tols, prefix: str = "poly_") -> dict:
    """Dataset-level polyline numbers from per-frame metric rows (list of dicts or a DataFrame; valid frames
    only), keys prefixed."""
    import pandas as pd
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if len(df) == 0:
        return {}
    out = {"poly_n_frames": int(len(df))}
    for t in tols:
        for k in ("prec", "rec", "f1"):
            out[f"poly_curve_{k}@{t:g}"] = float(df[f"curve_{k}@{t:g}"].mean())
        for n, g in df.groupby(df["n_pieces_gt"].clip(upper=3)):
            out[f"poly_curve_f1@{t:g}_pieces{n}{'+' if n == 3 else ''}"] = float(g[f"curve_f1@{t:g}"].mean())
    out["poly_chamfer_px"] = float(df["chamfer_px"].mean())
    out["poly_fp_len_px"] = float(df["fp_len_px"].mean())
    out["poly_order_flip_rate"] = float(df["order_flip"].mean())
    out["poly_end0_err_med"] = float(df["end0_err_px"].median())
    out["poly_endK_err_med"] = float(df["endK_err_px"].median())
    tp, fp, fn = (float(df[f"brk_{x}"].sum()) for x in ("tp", "fp", "fn"))
    out["poly_break_precision"] = tp / (tp + fp) if tp + fp else float("nan")
    out["poly_break_recall"] = tp / (tp + fn) if tp + fn else float("nan")
    out["poly_break_f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    for e in ("end0", "endK"):
        has = df[f"{e}_pred"] >= 0                   # -1: no end types (fields-only decoding)
        out[f"poly_{e}_type_acc"] = float((df[f"{e}_pred"] == df[f"{e}_gt"])[has].mean()) if has.any() else float("nan")
    if "curv_n" in df:                               # curvature in 1/1000 px (pooled over scored vertices)
        n = float(df["curv_n"].sum())
        out["poly_curv_mae_per_kpx"] = 1000 * float(df["curv_err_sum"].sum()) / n if n else float("nan")
        out["poly_turn_err_deg"] = float(df["turn_err_deg"].mean())
        out["poly_turn_err_deg_med"] = float(df["turn_err_deg"].median())
        out["poly_wiggle_deg"] = float(df["wiggle_deg"].mean())
        out["poly_wiggle_gt_deg"] = float(df["wiggle_gt_deg"].mean())
    if prefix != "poly_":
        out = {prefix + k[len("poly_"):]: v for k, v in out.items()}
    return out
