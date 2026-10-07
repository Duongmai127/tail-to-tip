"""
ellipse_regularizer.py

Ellipse-based shape regularizer for the needle segmentation + keypoint model.

Motivation: a suture needle is a circular arc, and the perspective projection of
a circle is an ellipse. So (1) the predicted needle mask should lie on a single
elliptical arc, and (2) the tail and tip keypoints are the endpoints of that arc
and should lie on the same ellipse.

The fitter is a batched, *weighted*, differentiable version of Fitzgibbon et al.
(1999) direct least-squares ellipse fitting, using the numerically stable
Halir & Flusser (1998) reduction. Differences from Fitzgibbon_et_al.py:

  * Weighted by soft mask probabilities, so gradients reach the mask logits
    (a thresholded point set has no gradient).
  * Enforces the ellipse constraint 4AC - B^2 = 1, so it always returns an
    ellipse (the original takes the smallest eigenvector of S with no
    constraint, which can return a hyperbola and NaN downstream).
  * Hartley-style normalization (centre + unit RMS radius) so the scatter
    matrix is well conditioned (pixel coords give cond(S) ~ 1e10).
  * The generalized eigenproblem is made symmetric via Cholesky, so we can
    use torch.linalg.eigh, whose gradients are stable here: the wanted
    eigenvalue is the unique positive one, so it is always well separated.
  * Fully batched, no .detach()/.cpu(), no Python control flow on tensors.
  * Loss is a Sampson (first-order geometric) distance, never the angle or
    axis lengths, which wrap around or blow up for degenerate fits.

Reference:
    Fitzgibbon, Pilu & Fisher (1999). Direct least square fitting of ellipses. TPAMI 21(5).
    Halir & Flusser (1998). Numerically stable direct least squares fitting of ellipses. WSCG.
"""

import contextlib

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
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
# Helpers
# --------------------------------------------------------------------------- #
def local_soft_argmax(heatmap_logits, radius=5):
    """
    Differentiable keypoint location: softmax-weighted mean of pixel coords in a
    (2r+1)^2 window around the hard argmax. A global soft-argmax is biased
    towards the image centre by the huge number of background pixels.

    Args:
        heatmap_logits: [B, K, H, W]
    Returns:
        [B, K, 2] (x, y) in pixel coords, same convention as decode_heatmap.
    """
    B, K, H, W = heatmap_logits.shape
    flat = heatmap_logits.reshape(B, K, H * W)
    idx = flat.detach().argmax(-1)                                      # [B,K]
    cy, cx = idx // W, idx % W
    off = torch.arange(-radius, radius + 1, device=heatmap_logits.device)
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    ys = (cy[..., None, None] + oy).clamp(0, H - 1).reshape(B, K, -1)
    xs = (cx[..., None, None] + ox).clamp(0, W - 1).reshape(B, K, -1)
    patch = torch.gather(flat, 2, ys * W + xs)                          # [B,K,P]
    wts = torch.softmax(patch.float(), -1)
    x = (wts * xs.float()).sum(-1)
    y = (wts * ys.float()).sum(-1)
    return torch.stack([x, y], -1)


def _pooled_grid(H, W, factor, device, dtype):
    """Pixel-centre coords (in full-res pixel units) of an avg-pooled grid."""
    h, w = H // factor, W // factor
    ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) * factor - 0.5
    xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) * factor - 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], -1).reshape(1, -1, 2)                  # [1, h*w, 2]


# --------------------------------------------------------------------------- #
# The regularizer
# --------------------------------------------------------------------------- #
def ellipse_regularizer(
    mask_logits,
    heatmap_logits,
    mask_gt,
    kp_valid,
    pool=4,
    prob_floor=0.3,
    min_gt_pixels=200,
    min_pred_pixels=20,
    min_sample_dice=0.5,
    kp_radius=5,
    huber_delta_px=3.0,
    detach_conic_for_kp=True,
):
    """
    Two ellipse-consistency terms, averaged over the samples where a fit is
    meaningful.

      loss_shape: robust mean distance of the predicted needle pixels (weighted
                  by probability) to the ellipse fitted to those same pixels.
                  Pushes down off-arc false positives (specular highlights,
                  other instruments) and rewards a clean single arc.
      loss_kp:    robust distance of the soft-argmax tail/tip to that ellipse,
                  only for keypoints that are visible in the ground truth.
                  Ties the keypoint head to the mask geometry.

    Args:
        mask_logits:    [B,1,H,W]
        heatmap_logits: [B,2,H,W]  (tail, tip)
        mask_gt:        [B,1,H,W]  used only to decide which samples to regularize
        kp_valid:       [B,2]
        pool:           mask is avg-pooled by this factor before fitting (speed).
        prob_floor:     pixels below this probability get zero weight, so the
                        sea of near-zero background doesn't drag the fit.
        min_gt_pixels:  skip samples whose GT needle has fewer pixels (full res).
        min_pred_pixels: skip samples with fewer predicted needle pixels (p > 0.5)
                        on the pooled grid (each pooled pixel = pool^2 full-res px).
        min_sample_dice: skip samples whose (thresholded) predicted mask has a
                        Dice below this vs. the GT. Fitting an ellipse to a
                        prediction that doesn't resemble the needle gives
                        meaningless gradients; the regularizer is meant to
                        refine near-correct predictions. 0 disables the gate.
        huber_delta_px: Huber transition (px); needle thickness is a few px,
                        so residuals below this are treated quadratically.
        detach_conic_for_kp: if True, the keypoint term only moves the keypoints,
                        not the mask (the mask has dense supervision and is the
                        more reliable signal).

    Returns:
        loss_shape, loss_kp (float32 scalars, in pixels), n_valid (int)
    """
    out_dev = mask_logits.device
    zero = mask_logits.new_zeros(()).float()
    # Apple MPS has no float64: do the (small) fit on the CPU there instead.
    dev = torch.device("cpu") if out_dev.type == "mps" else out_dev
    # Fit in float64 regardless of AMP; the matrices are tiny so this is cheap.
    no_amp = torch.autocast("cuda", enabled=False) if dev.type == "cuda" else contextlib.nullcontext()

    with no_amp:
        Bsz, _, H, W = mask_logits.shape
        mask_logits = mask_logits.to(dev)
        mask_gt = mask_gt.to(dev)
        kp_valid = kp_valid.to(dev)

        gt_area = mask_gt.flatten(1).sum(1)                             # [B]
        prob = torch.sigmoid(mask_logits.double())
        prob = F.avg_pool2d(prob, pool) if pool > 1 else prob
        w = F.relu(prob - prob_floor).flatten(1)                        # [B,N]

        pred_px = (prob.detach().flatten(1) > 0.5).sum(1)
        with torch.no_grad():
            pred_bin = (mask_logits.detach() > 0).flatten(1).double()
            gt_flat = mask_gt.flatten(1).double()
            sample_dice = 2 * (pred_bin * gt_flat).sum(1) / (pred_bin.sum(1) + gt_flat.sum(1) + 1e-6)
        valid = (gt_area >= min_gt_pixels) & (pred_px >= min_pred_pixels) & (sample_dice >= min_sample_dice)
        idx = valid.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return zero, zero, 0

        grid = _pooled_grid(H, W, pool, dev, torch.float64)             # [1,N,2]
        w_v = w[idx]
        xy = grid.expand(idx.numel(), -1, -1)

        conic, center, scale, _ = fit_ellipse_weighted(xy, w_v)

        # ---- shape term: weighted robust distance of predicted pixels to their ellipse
        d2 = sampson_sq_dist(conic, center, scale, xy)                  # [b,N] px^2
        d = (d2 + 1e-6).sqrt()
        rho = F.huber_loss(d, torch.zeros_like(d), reduction="none", delta=huber_delta_px)
        loss_shape = ((w_v * rho).sum(1) / w_v.sum(1).clamp_min(1e-9)).mean()

        # ---- keypoint term: visible tail/tip should sit on the same ellipse
        kp_xy = local_soft_argmax(heatmap_logits[idx.to(heatmap_logits.device)].float(),
                                  kp_radius).to(dev).double()           # [b,2,2]
        kv = kp_valid[idx].double()                                     # [b,2]
        c_kp = (conic.detach(), center.detach(), scale.detach()) if detach_conic_for_kp \
            else (conic, center, scale)
        dk = (sampson_sq_dist(*c_kp, kp_xy) + 1e-6).sqrt()              # [b,2]
        rk = F.huber_loss(dk, torch.zeros_like(dk), reduction="none", delta=huber_delta_px)
        loss_kp = (rk * kv).sum() / kv.sum().clamp_min(1.0)

    return loss_shape.float().to(out_dev), loss_kp.float().to(out_dev), int(idx.numel())
