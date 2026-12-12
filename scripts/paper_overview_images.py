"""
Tile images of the method overview figure (figure.tex): one test frame, run through the field-decoding
model (E1), and every intermediate of the parameter-free keypoint constructor (polyline.decode_fields),
re-run step by step with the same functions and settings.

  (a) a_input        input frame (crop)
      a_centerline   centerline heatmap sigmoid(h), before the threshold (jet)
      a_direction    predicted direction field on the shaft (h >= 0.5), colour-coded (hue = direction, colour-wheel
                     key), on black; off the shaft a grid of dim grey arrows: a synthetic field (--direction-bg dummy,
                     illustrative), the model's own unsupervised field (real) or none; dashed square = the zoom
      a_direction_zoom  the zoom: large white arrows of the predicted field on the ridge (h >= 0.5) over a translucent
                     highlight of the shaft in the field colour; dim background arrows as in a_direction
      a_keypoints    tail/tip heatmaps (max of the two sigmoid channels, jet)
      a_mask         segmentation sigmoid(M)
  (b) b1_threshold   sigmoid(h) > 0.5
      b2_skeleton    skeleton (grey) and the smoothed longest path of every piece (white)
      b3_chain       pieces chained end to end; the gap between pieces (dashed) is a break
      b4_orient      chain (grey) with the direction field along it (arrows)
      b5_points      K ordered points (tail -> tip ramp of the paper figures); dashed square = the zoom
      b6_points_zoom the zoom: the sampled points of the tip-side piece, large, first/last index marked
      b6_output      K points and the detected tail on the input frame

All tiles share one square crop around the needle and are written as cropped PDFs (lines vector, images at
their native pixels) plus PNG previews. The head outputs of (a) are the raw sigmoid probabilities (heatmaps jet, mask inferno, no
threshold); the direction tile shows the raw field on the heatmap ridge, not the decoded chain. The decoding steps
of (b) are black and white; the ordered points use the ramp of the other paper figures (ORDER_RAMP). The script checks
that the re-run decoder reproduces the points stored in the evaluation's per_frame.csv.

    # pick a frame: contact sheet of the candidates (tail visible, tip hidden, 2 pieces, correct in all seeds)
    uv run python scripts/paper_overview_images.py --candidates
    # write the tiles of one frame (per_frame idx)
    uv run python scripts/paper_overview_images.py --idx 1557 --out figures/overview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_seed_figures import ORDER_RAMP  # noqa: E402

from curved_needle_tracking.config import Config  # noqa: E402
from curved_needle_tracking.dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataset  # noqa: E402
from curved_needle_tracking.evaluation import load_model  # noqa: E402
from curved_needle_tracking.skeleton import (chain, longest_paths, sample_pieces_with_ends, skeletonize,  # noqa: E402
                                             smooth)

SEEDS = (29, 42, 127)


def candidates(root: Path) -> pd.DataFrame:
    """Test frames with the tail visible, the tip hidden and 2 visible GT pieces where every seed of E1 gets the
    order, the break and the tail right, predicts no tip and reaches curve F1 >= 0.95."""
    d = {s: pd.read_csv(root / f"E1_s{s}/test_sequences/per_frame.csv") for s in SEEDS}
    a = d[SEEDS[0]]
    ok = ((a.tail_visible == 1) & (a.tip_visible == 0) & (a.poly_n_pieces_gt == 2)).to_numpy().copy()
    for df in d.values():
        ok &= ((df.poly_valid == 1) & (df.poly_order_flip == 0) & (df["poly_curve_f1@5"] >= 0.95)
               & (df.poly_brk_tp >= 1) & (df.poly_brk_fp == 0) & (df.poly_brk_fn == 0)
               & (df.tail_tp == 1) & (df.tip_present == 0)).to_numpy()
    chord = np.hypot(a.poly_gK_x - a.poly_g0_x, a.poly_gK_y - a.poly_g0_y)
    out = a.loc[ok, ["idx", "seq", "frame", "tail_pred_x", "tail_pred_y", "poly_pts"]].copy()
    out["chord"] = chord[ok]
    out["f1_mean"] = np.mean([df.loc[ok, "poly_curve_f1@5"] for df in d.values()], 0)
    return out.sort_values("chord", ascending=False)


def run(model, ds, i, device):
    """Image [H,W,3] float RGB, sigmoid maps of one dataset item, and its GT record."""
    item = ds[i]
    x = item["image"][None].to(device)
    with torch.no_grad():
        mask, heat, _, aux = model(x, return_aux=True)
    img = (item["image"].permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
    sig = lambda t: torch.sigmoid(t.float())[0].cpu().numpy()
    field = aux["field"].float()[0].cpu().numpy()
    return img, sig(mask)[0], sig(heat), field, item


def decode_steps(field, K, smooth_px, heat_thresh=0.5, min_px=4.0):
    """polyline.decode_fields, step by step (same functions, same order)."""
    heat = 1 / (1 + np.exp(-field[0]))
    m = (heat > heat_thresh).astype(np.uint8)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    skel = skeletonize(m > 0)
    paths = longest_paths(skel, lab, list(range(1, n)))
    pieces = [smooth(q, smooth_px) if smooth_px > 0 else q for q in paths.values() if len(q) >= 2]
    pieces = [q for q in pieces if np.linalg.norm(np.diff(q, axis=0), axis=1).sum() >= min_px]
    if len(pieces) > K // 2:
        pieces = sorted(pieces, key=len, reverse=True)[:K // 2]
    chained = chain([q.copy() for q in pieces])
    tan = field[1:] / np.maximum(np.linalg.norm(field[1:], axis=0, keepdims=True), 1e-6)
    score = 0.0
    for q in chained:
        dq = np.diff(q, axis=0)
        xi, yi = q[:-1, 0].astype(int), q[:-1, 1].astype(int)
        score += float((tan[0, yi, xi] * dq[:, 0] + tan[1, yi, xi] * dq[:, 1]).sum())
    oriented = [q[::-1] for q in reversed(chained)] if score < 0 else chained
    pts, idx = sample_pieces_with_ends(oriented, K)
    return dict(heat=heat, binary=m, skel=skel, pieces=pieces, chained=chained, score=score,
                oriented=oriented, tan=tan, pts=pts, piece_idx=idx)


def crop_box(xy, size, margin=0.22, min_side=160):
    """Square crop [x0, y0, side] around the points, inside the image."""
    lo, hi = xy.min(0), xy.max(0)
    side = max(float((hi - lo).max()) * (1 + 2 * margin), min_side)
    side = min(side, size)
    c = (lo + hi) / 2
    x0 = float(np.clip(c[0] - side / 2, 0, size - side))
    y0 = float(np.clip(c[1] - side / 2, 0, size - side))
    return x0, y0, side


def ramp(n):
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("order", list(ORDER_RAMP))
    return [cm(t) for t in np.linspace(0, 1, n)]


def tile(out, name, box, draw, px=520):
    """One square tile: draw(ax) in image coordinates, cropped to box, saved without margins."""
    import matplotlib.pyplot as plt
    x0, y0, side = box
    fig = plt.figure(figsize=(px / 200, px / 200), dpi=200, facecolor="black")   # axis("off") hides the axes patch
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("black")
    draw(ax)
    ax.set_xlim(x0, x0 + side)
    ax.set_ylim(y0 + side, y0)
    ax.axis("off")
    for ext in ("pdf", "png"):          # the axes fill the figure: the saved page is the crop, no margin
        fig.savefig(out / f"{name}.{ext}", dpi=200, facecolor="black")
    plt.close(fig)


def field_arrows(ax, pieces, tan, step, color, length, lw=1.1):
    """Arrows of the predicted direction field, sampled every `step` px of arc length along the pieces."""
    for q in pieces:
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        for t in np.arange(step / 2, s[-1], step):
            j = int(np.searchsorted(s, t))
            p = q[min(j, len(q) - 1)]
            v = tan[:, int(p[1]), int(p[0])]
            a, b = p - v * length / 2, p + v * length / 2
            ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25",
                                                            color=color, lw=lw, shrinkA=0, shrinkB=0))


def ridge_points(heat, box, spacing, min_heat):
    """Pixels of the heatmap ridge inside box (heat >= min_heat), strongest first, at least `spacing` px apart."""
    x0, y0, side = box
    ys, xs = np.nonzero(heat >= min_heat)
    keep = (xs >= x0) & (xs < x0 + side) & (ys >= y0) & (ys < y0 + side)
    ys, xs = ys[keep], xs[keep]
    chosen = []
    for k in np.argsort(-heat[ys, xs]):
        q = np.array([xs[k], ys[k]], float)
        if all(np.hypot(*(q - c)) >= spacing for c in chosen):
            chosen.append(q)
    return np.array(chosen).reshape(-1, 2)


def dummy_field(H, W, seed=0):
    """Smooth synthetic unit-vector field [2,H,W] (fixed seed): illustrative background only."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(2, H // 96 + 2, W // 96 + 2))              # coarse random vectors -> smooth field
    v = np.stack([cv2.resize(c, (W, H), interpolation=cv2.INTER_CUBIC) for c in v])
    v = np.stack([cv2.GaussianBlur(c, (0, 0), 48) for c in v])
    return v / np.maximum(np.linalg.norm(v, axis=0, keepdims=True), 1e-6)


def grid_arrows(ax, vec, heat, box, n, length, color, width, clear_px, head=3.0, skip_frac=None):
    """Background arrows of the field `vec` on an n x n grid over box, skipping grid points within clear_px of
    the shaft (heat >= 0.1), so the predicted field on the shaft stays unobstructed, and inside skip_frac
    (x0, x1, y0, y1 as fractions of the box, y down; e.g. under the colour wheel)."""
    x0, y0, side = box
    near = cv2.dilate((heat >= 0.1).astype(np.uint8), np.ones((2 * clear_px + 1,) * 2, np.uint8)) > 0
    c = (np.arange(n) + 0.5) * side / n
    xs, ys = np.meshgrid(x0 + c, y0 + c)
    xi, yi = xs.round().astype(int).clip(0, heat.shape[1] - 1), ys.round().astype(int).clip(0, heat.shape[0] - 1)
    ok = ~near[yi, xi]
    if skip_frac is not None:
        fx, fy = (xs - x0) / side, (ys - y0) / side
        ok &= ~((fx >= skip_frac[0]) & (fx <= skip_frac[1]) & (fy >= skip_frac[2]) & (fy <= skip_frac[3]))
    ax.quiver(xs[ok], ys[ok], vec[0][yi, xi][ok], vec[1][yi, xi][ok], angles="xy", scale_units="xy",
              scale=1 / length, pivot="mid", color=color, width=width, headwidth=head, headlength=head,
              headaxislength=head * 0.9)


def dense_field_arrows(ax, heat, tan, box, spacing, color, length, lw=1.1, min_heat=0.2):
    """The raw direction field, not the decoded chain: arrows at pixels of the predicted heatmap ridge
    (heat >= min_heat, strongest first, at least `spacing` px apart), each showing the field at its pixel."""
    x0, y0, side = box
    ys, xs = np.nonzero(heat >= min_heat)
    keep = (xs >= x0) & (xs < x0 + side) & (ys >= y0) & (ys < y0 + side)
    ys, xs = ys[keep], xs[keep]
    chosen = []
    for k in np.argsort(-heat[ys, xs]):
        p = np.array([xs[k], ys[k]], float)
        if all(np.hypot(*(p - q)) >= spacing for q in chosen):
            chosen.append(p)
    for p in chosen:
        v = tan[:, int(p[1]), int(p[0])]
        ax.annotate("", xy=p + v * length / 2, xytext=p - v * length / 2,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=color, lw=lw,
                                    shrinkA=0, shrinkB=0))


def arc_outline(q, radius, size, up=8):
    """Closed outline(s) [n,2] of the band of half-width `radius` px around the polyline q (round caps): the
    band is rasterised `up` times finer than the image and its contour traced, so the outline is smooth."""
    m = np.zeros((size * up, size * up), np.uint8)
    cv2.polylines(m, [np.round(q * up).astype(np.int32)], False, 255, thickness=int(round(2 * radius * up)),
                  lineType=cv2.LINE_AA)
    cs, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [np.vstack([c[:, 0], c[:1, 0]]).astype(float) / up for c in cs]


# hue of a direction theta (image axes, y down): HUE_OFFSET + HUE_SIGN * theta / 2pi (mod 1). Any rotation or
# reflection of the colour wheel is a valid key; this one puts the two pieces of the overview frame (field
# directions ~44 and ~129 deg) on bright hues, orange-red and purple, instead of dark blue on black.
HUE_OFFSET, HUE_SIGN = 0.162, -1.0


def direction_hue(theta):
    return np.mod(HUE_OFFSET + HUE_SIGN * theta / (2 * np.pi), 1.0)


def orientation_rgb(tan, heat, background="dummy", lo=0.35, hi=0.5, bg_value=0.3, bg_sat=0.55, seed=0):
    """Colour-coded direction field: hue = angle of the unit vector (image axes, y down), full saturation.

    The predicted field is shown where the decoder reads it, the thresholded centerline heatmap (h >= hi = 0.5),
    with a soft edge from h = lo; elsewhere the tile shows `background`, dimmed (bg_value) and desaturated (bg_sat):
      "dummy"  a smooth synthetic orientation field (fixed seed); illustrative only, the model is never
               trained to predict a direction off the shaft
      "real"   the model's own (unsupervised) field there
      "none"   black"""
    from matplotlib.colors import hsv_to_rgb
    H, W = heat.shape
    hue = lambda t: direction_hue(np.arctan2(t[1], t[0]))
    ones = np.ones((H, W))
    shaft = hsv_to_rgb(np.stack([hue(tan), ones, ones], -1))
    if background == "dummy":
        v = dummy_field(H, W, seed)
        bg = hsv_to_rgb(np.stack([hue(v), bg_sat * ones, bg_value * ones], -1))
    elif background == "real":
        bg = hsv_to_rgb(np.stack([hue(tan), bg_sat * ones, bg_value * ones], -1))
    else:
        bg = np.zeros((H, W, 3))
    a = np.clip((heat - lo) / (hi - lo), 0, 1)[..., None]
    return a * shaft + (1 - a) * bg


def color_wheel(n=201):
    """RGBA colour key of orientation_rgb: hue = direction from the centre (image axes, y down), ring only."""
    from matplotlib.colors import hsv_to_rgb
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    r = np.hypot(x, y)
    rgb = hsv_to_rgb(np.stack([direction_hue(np.arctan2(y, x)), np.ones_like(r), np.ones_like(r)], -1))
    alpha = ((r <= 1) & (r >= 0.45)).astype(float)
    return np.concatenate([rgb, alpha[..., None]], -1)


def zoom_box(piece, side):
    """Square [x0, y0, side] centred on the arc-length midpoint of a piece."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(piece, axis=0), axis=1))])
    c = piece[min(int(np.searchsorted(s, s[-1] / 2)), len(piece) - 1)]
    side = float(round(side))
    return float(round(c[0] - side / 2)), float(round(c[1] - side / 2)), side


def plt_rect(*args, **kw):
    from matplotlib.patches import Rectangle
    return Rectangle(*args, **kw)


def write_tiles(img, mask, heat_kp, field, steps, tail_xy, box, out, direction_bg="dummy"):
    H = img.shape[0]
    ext = (-0.5, H - 0.5, H - 0.5, -0.5)
    # interpolation "none": the PDF embeds the native pixels and the viewer scales them (sharp when zoomed)
    gray = dict(cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="none")
    prob = dict(cmap="inferno", vmin=0, vmax=1, extent=ext, interpolation="none")   # raw head probabilities
    heatmap = dict(prob, cmap="jet")                                                # heatmaps: blue = 0, red = 1
    side = box[2]
    lw = max(1.2, 520 / side * 0.9)              # line width that reads at the tile size
    step = side / 12                             # arrow spacing along the shaft
    arrow_len = side / 11
    pts, pidx = steps["pts"], steps["piece_idx"]

    def poly(ax, pieces, color, lw_, ls="-"):
        for q in pieces:
            ax.plot(q[:, 0], q[:, 1], ls, color=color, lw=lw_, solid_capstyle="round")

    def dots(ax, edge="white"):
        for (x, y), c in zip(pts, ramp(len(pts))):
            ax.plot(x, y, "o", ms=max(4.5, 0.012 * 520 * 1.0), mfc=c, mec=edge, mew=0.7)

    def tail_marker(ax, color, casing=None):
        if casing is not None:                               # dark rim so the square reads on light pixels too
            ax.plot(*tail_xy, "s", ms=9, mfc="none", mec=casing, mew=3.4)
        ax.plot(*tail_xy, "s", ms=9, mfc="none", mec=color, mew=1.8)

    # (a) raw head outputs, before any threshold
    tile(out, "a_input", box, lambda ax: ax.imshow(img, extent=ext, interpolation="none"))
    tile(out, "a_centerline", box, lambda ax: ax.imshow(steps["heat"], **heatmap))

    # direction field: the predicted field on the shaft, colour-coded (hue = direction, colour wheel), on black;
    # off the shaft a grid of dim arrows (--direction-bg: synthetic illustrative field | the model's own | none)
    rgb = orientation_rgb(steps["tan"], steps["heat"], background="none")
    H_, W_ = steps["heat"].shape
    bg_vec = {"dummy": lambda: dummy_field(H_, W_), "real": lambda: steps["tan"], "none": lambda: None}[direction_bg]()
    zoom = zoom_box(steps["oriented"][1], side * 0.2)           # middle of the second (tip-side) piece
    zoom_highlight_alpha = 0.4                                  # opacity of the shaft highlight in the zoom
    zx, zy, zs = zoom

    def direction(ax):
        ax.imshow(rgb, extent=ext, interpolation="none")
        if bg_vec is not None:
            grid_arrows(ax, bg_vec, steps["heat"], box, n=13, length=side / 20, color="0.55", width=0.006,
                        clear_px=int(side / 40), skip_frac=(0.67, 1.0, 0.0, 0.33))   # wheel corner
        ax.add_patch(plt_rect((zx, zy), zs, zs, fill=False, ec="white", lw=1.4, ls=(0, (3, 2))))
        wheel = ax.inset_axes([0.70, 0.70, 0.27, 0.27])         # colour key of the direction (image axes)
        wheel.imshow(color_wheel(), interpolation="bilinear")
        wheel.axis("off")
    tile(out, "a_direction", box, direction)

    def direction_zoom(ax):                                     # the predicted vectors on the shaft, large
        ax.set_facecolor("black")
        if bg_vec is not None:
            grid_arrows(ax, bg_vec, steps["heat"], zoom, n=7, length=zs / 12, color="0.5", width=0.010,
                        clear_px=3)
        # translucent highlight of the shaft: the predicted field colour (hue = direction) where h >= 0.5
        hl = np.clip((steps["heat"] - 0.35) / 0.15, 0, 1) * zoom_highlight_alpha
        ax.imshow(np.concatenate([orientation_rgb(steps["tan"], np.ones_like(steps["heat"]), background="none"),
                                  hl[..., None]], -1), extent=ext, interpolation="none", zorder=2)
        q = ridge_points(steps["heat"], zoom, spacing=zs / 9, min_heat=0.5)   # on the decoded ridge (h >= 0.5)
        xi, yi = q[:, 0].astype(int), q[:, 1].astype(int)
        u, v = steps["tan"][0][yi, xi], steps["tan"][1][yi, xi]
        ax.quiver(q[:, 0], q[:, 1], u, v, angles="xy", scale_units="xy", scale=1 / (zs / 8.5), pivot="mid",
                  color="white", width=0.022, headwidth=3.2, headlength=3.4, headaxislength=3.0,
                  edgecolor="black", linewidth=0.6, zorder=3)
    tile(out, "a_direction_zoom", zoom, direction_zoom, px=800)
    # position of the zoom square inside the a_direction tile (fractions, y down), for the connector lines
    (out / "a_direction_zoom.tex").write_text(
        "% written by scripts/paper_overview_images.py: zoom square in the a_direction tile (fractions, y down)\n"
        f"\\def\\zoomfx{{{(zx - box[0]) / side:.4f}}}\\def\\zoomfy{{{(zy - box[1]) / side:.4f}}}"
        f"\\def\\zoomfs{{{zs / side:.4f}}}\n")
    tile(out, "a_keypoints", box, lambda ax: ax.imshow(heat_kp.max(0), **heatmap))   # tail and tip channels
    tile(out, "a_mask", box, lambda ax: ax.imshow(mask, **prob))

    tile(out, "b1_threshold", box, lambda ax: ax.imshow(steps["binary"], **gray))

    def skeleton(ax):
        ax.imshow(steps["skel"] * 0.45, **gray)              # all skeleton pixels, side branches included
        poly(ax, steps["pieces"], "white", lw * 0.8)         # smoothed longest path of each piece
    tile(out, "b2_skeleton", box, skeleton)

    def chained(ax):
        poly(ax, steps["chained"], "white", lw)
        q = steps["chained"]
        for a, b in zip(q[:-1], q[1:]):                      # the step across a gap = break
            ax.plot([a[-1, 0], b[0, 0]], [a[-1, 1], b[0, 1]], "--", color="0.6", lw=lw * 0.8, dashes=(3, 2))
    tile(out, "b3_chain", box, chained)

    def orient(ax):
        poly(ax, steps["oriented"], "0.45", lw)
        field_arrows(ax, steps["oriented"], steps["tan"], step, "white", arrow_len)
    tile(out, "b4_orient", box, orient)

    # zoom of step (5): the sampled points of the second (tip-side) piece, as in the a_direction zoom; square
    # around the whole piece. `first` holds that piece's points, g0 the global index (0-based) of its first point
    zpiece = np.unique(pidx)[min(1, len(np.unique(pidx)) - 1)]
    g0 = int(np.flatnonzero(pidx == zpiece)[0])
    first = pts[pidx == zpiece]
    lo_, hi_ = first.min(0), first.max(0)
    kside = float(round(max(hi_ - lo_) * 1.35 + 12))
    kc = (lo_ + hi_) / 2
    kzoom = (float(round(kc[0] - kside / 2)), float(round(kc[1] - kside / 2)), kside)

    def points(ax):
        poly(ax, steps["oriented"], "0.35", lw * 0.6)
        dots(ax)
        ax.add_patch(plt_rect(kzoom[:2], kside, kside, fill=False, ec="white", lw=1.4, ls=(0, (3, 2))))
    tile(out, "b5_points", box, points)

    def points_zoom(ax):                                        # large dots, numbered tail -> tip
        ax.set_facecolor("black")
        ax.plot(steps["oriented"][zpiece][:, 0], steps["oriented"][zpiece][:, 1], "-", color="0.45", lw=2.2,
                solid_capstyle="round")
        cols = ramp(len(pts))
        n_first = len(first)
        nrm = np.gradient(first, axis=0) @ np.array([[0, 1], [-1, 0]])   # normal of the piece at each point
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        for k, (x, y) in enumerate(first):
            ax.plot(x, y, "o", ms=17, mfc=cols[g0 + k], mec="white", mew=1.2, zorder=3)
            if k in (0, n_first - 1):                            # index of the first and last point of the piece
                tx, ty = np.array([x, y]) + nrm[k] * kside * 0.14
                ax.text(tx, ty, str(g0 + k + 1), color="white", fontsize=24, fontweight="bold", ha="center", va="center", zorder=4)
    tile(out, "b6_points_zoom", kzoom, points_zoom, px=700)
    (out / "b6_points_zoom.tex").write_text(
        "% written by scripts/paper_overview_images.py: zoom square in the b5_points tile (fractions, y down)\n"
        f"\\def\\kzoomfx{{{(kzoom[0] - box[0]) / side:.4f}}}\\def\\kzoomfy{{{(kzoom[1] - box[1]) / side:.4f}}}"
        f"\\def\\kzoomfs{{{kside / side:.4f}}}\n")

    def output(ax):
        ax.imshow(img, extent=ext, interpolation="none")
        for j in np.unique(pidx):                            # outline each keypoint arc segment (piece), hollow,
            for c in arc_outline(pts[pidx == j], radius=side * 0.045, size=H):   # none across gaps
                ax.plot(c[:, 0], c[:, 1], "-", color="black", lw=3.2, solid_joinstyle="round")
                ax.plot(c[:, 0], c[:, 1], "-", color="white", lw=1.6, solid_joinstyle="round")
        dots(ax)
        tail_marker(ax, "white", casing="black")
    tile(out, "b6_output", box, output)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="outputs/polyline")
    p.add_argument("--seed", type=int, default=29, help="E1 checkpoint that draws the tiles")
    p.add_argument("--idx", type=int, default=None, help="per_frame idx (= test dataset index) of the frame")
    p.add_argument("--candidates", action="store_true", help="contact sheet of the candidate frames")
    p.add_argument("--n", type=int, default=12, help="candidates on the contact sheet")
    p.add_argument("--out", default="figures/overview")
    p.add_argument("--device", default="cpu")
    p.add_argument("--direction-bg", default="dummy", choices=["dummy", "real", "none"],
                   help="background arrows of a_direction and its zoom: synthetic field (illustrative), the model's own field, or none")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = root / f"E1_s{a.seed}"
    cfg = Config.load(run_dir / "config.yaml")
    ds = build_dataset(cfg, "test", augment=False)
    cand = candidates(root)
    print(f"{len(cand)} candidates")
    pf = pd.read_csv(run_dir / "test_sequences/per_frame.csv").set_index("idx")
    model, _ = load_model(cfg, run_dir / "best_model.pt", torch.device(a.device))
    vids = sorted(pf.seq.unique())

    if a.candidates:
        import matplotlib.pyplot as plt
        rows = cand.head(a.n)
        fig, axes = plt.subplots(2, len(rows), figsize=(2.0 * len(rows), 4.2))
        for k, (_, r) in enumerate(rows.iterrows()):
            img, mask, hk, field, item = run(model, ds, int(r.idx), torch.device(a.device))
            st = decode_steps(field, cfg.poly_points, cfg.field_smooth_px)
            box = crop_box(np.concatenate(st["oriented"]), img.shape[0])
            for ax in axes[:, k]:
                ax.set_xlim(box[0], box[0] + box[2]); ax.set_ylim(box[1] + box[2], box[1]); ax.axis("off")
            axes[0, k].imshow(img)
            axes[0, k].set_title(f"idx {int(r.idx)}  V{vids.index(r.seq) + 1}\nchord {r.chord:.0f}  F1 {r.f1_mean:.3f}",
                                 fontsize=7)
            axes[1, k].imshow(img)
            axes[1, k].scatter(st["pts"][:, 0], st["pts"][:, 1], c=ramp(len(st["pts"])), s=10, ec="white", lw=0.4)
            axes[1, k].plot(r.tail_pred_x, r.tail_pred_y, "s", mfc="none", mec="white", ms=6)
        fig.tight_layout()
        fig.savefig(out / "candidates.png", dpi=150)
        print(f"wrote {out / 'candidates.png'}")
        return

    i = a.idx if a.idx is not None else int(cand.idx.iloc[0])
    r = pf.loc[i]
    img, mask, hk, field, item = run(model, ds, i, torch.device(a.device))
    st = decode_steps(field, cfg.poly_points, cfg.field_smooth_px)
    stored = np.array([[float(v) for v in s.split(",")] for s in r.poly_pts.split(";")])
    err = float(np.abs(stored - st["pts"]).max())
    print(f"idx {i} (V{vids.index(r.seq) + 1}): {len(st['pieces'])} pieces, orientation score {st['score']:.1f}, "
          f"max |re-run - stored| {err:.2f} px")
    if err > 2.0:
        print("warning: the re-run decoder differs from the stored evaluation output")
    tail_xy = np.array([r.tail_pred_x, r.tail_pred_y])
    box = crop_box(np.concatenate(st["oriented"] + [tail_xy[None]]), img.shape[0])
    write_tiles(img, mask, hk, field, st, tail_xy, box, out, a.direction_bg)
    print(f"wrote {len(list(out.glob('[ab]*.pdf')))} tiles (pdf + png preview) to {out}")


if __name__ == "__main__":
    main()
