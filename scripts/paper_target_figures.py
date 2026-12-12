"""
Paper figures of the ground-truth target pipeline of the shaft-field head, redrawn for one frame:

  fig_target_centerline   1 mask + visible keypoints, 2 skeleton and its longest path per piece,
                          3 smoothed pieces chained end to end by proximity (keypoints not used),
                          4 chain oriented by the visible keypoint(s) and cut there,
                          5 the centerline target (gaussian of the distance to the pieces, none across gaps)
  fig_target_direction    1 ordered centerline (tail -> tip), 2 direction target (unit tail -> tip tangent,
                          hue = angle), 3 where the direction loss applies (mask pixels near the centerline,
                          oriented frames only)
  fig_target_skeleton     close-up of step 2 on one mask piece: 1 the piece and its skeleton, 2 a close-up of a
                          side branch thinning leaves (blunt ends, boundary bumps), 3 the longest end-to-end path
                          kept, the side branch and the extra pixels of diagonal steps it drops

Steps 1-4 re-run the GT pipeline of scripts/sample_centerline_points.py (same functions, same smoothing) on
the native-resolution mask; the targets of 5 and the direction figure come from NeedleDataset at img_size,
without augmentation, so they are exactly what the network is trained on. The script checks that the
re-run pieces match the stored "centerline_pieces" of the record.

The default frame is a test frame with 3 visible pieces and one visible endpoint whose chain had to be
reversed (pass --pick N to take another candidate; the candidates are printed). The skeleton close-up
uses the test piece whose side branch reaches farthest from the longest path (--skel-pick N for the N-th).
Side branches are rare (a few % of frames); most dropped pixels are the extra pixels of diagonal steps. No video name is drawn.

    uv run python scripts/paper_target_figures.py --config configs/local/polyline768.yaml --split test \
        --out outputs/paper/targets
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_figures import INK, INK2, save, style  # noqa: E402
from select_mask_pieces import keep_pieces  # noqa: E402

from curved_needle_tracking.config import Config  # noqa: E402
from curved_needle_tracking.dataset import build_dataset, keypoint_validity, remap_path  # noqa: E402
from curved_needle_tracking.skeleton import (THINNING, Chain, fill_holes, longest_paths, skeletonize,  # noqa: E402
                                             smooth)
from curved_needle_tracking.skeleton import chain as chain_pieces  # noqa: E402

PIECE_C = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]      # pieces in chain order
MASK_C, CUT_C, SPUR_C = "#d9d9d9", "#9a9a9a", "#ec4647"


# ---- the GT pipeline, step by step (sample_centerline_points.process_frame) -------------------------
def load_mask(ann: dict, remap: dict) -> np.ndarray:
    m = cv2.imread(remap_path(ann["mask_path"], remap), cv2.IMREAD_GRAYSCALE)
    if ann.get("mask_filtered", True):
        return m > 0
    raw = cv2.imread(remap_path(ann["raw_mask_path"], remap), cv2.IMREAD_GRAYSCALE)
    return keep_pieces(raw, ann["keep_seeds"])


def trunks(mask: np.ndarray):
    """Hole-filled mask, component labels, skeleton, component -> longest path (x, y px; the trunk)."""
    m = fill_holes(mask)
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    skel = skeletonize(m, THINNING["zhangsuen"])
    return m, lab, skel, longest_paths(skel, lab, list(range(1, n)))


def pipeline(ann: dict, mask: np.ndarray, smooth_px: int) -> dict:
    m, _, skel, paths = trunks(mask)
    paths = list(paths.values())
    pieces = [smooth(p, smooth_px) for p in paths]
    pieces = [p for p in pieces if len(p) >= 2] or pieces
    chained = chain_pieces([p.copy() for p in pieces])
    tv, pv = keypoint_validity(ann)
    vis = {k: np.asarray(ann[f"{k}_coords"], float) for k, ok in (("tail", tv), ("tip", pv)) if ok}
    a, b = chained[0][0], chained[-1][-1]
    keep = sum(np.linalg.norm(q - (a if k == "tail" else b)) for k, q in vis.items())
    flip = sum(np.linalg.norm(q - (b if k == "tail" else a)) for k, q in vis.items())
    oriented = [p[::-1] for p in reversed(chained)] if flip < keep else chained
    C = Chain(oriented)
    s_cut = {"tail": 0.0, "tip": C.total}
    for k, q in vis.items():
        s_cut[k] = C.project(q)[0]
    cut = C.cut(s_cut["tail"], s_cut["tip"])
    if "tail" in vis:
        cut[0] = np.vstack([vis["tail"], cut[0][1:]])
    if "tip" in vis:
        cut[-1] = np.vstack([cut[-1][:-1], vis["tip"]])
    removed = C.cut(0.0, s_cut["tail"]) + C.cut(s_cut["tip"], C.total)
    return dict(mask=m, skel=skel, paths=paths, chained=chained, flipped=flip < keep, oriented=oriented,
                cut=cut, removed=[r for r in removed if len(r) > 1], vis=vis)


def match_px(cut: list, stored: list) -> float:
    """Largest distance from a stored GT piece point to the re-run pieces (px)."""
    P = np.vstack(cut)
    return max(float(np.min(np.linalg.norm(P - q, axis=1))) for s in stored for q in np.asarray(s))


# ---- drawing ------------------------------------------------------------------------------------------
def frame_axes(ax, box):
    x0, y0, x1, y1 = box
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_visible(False)


def show_mask(ax, mask, color=MASK_C, extent=None):
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask] = list(_rgb(color)) + [1.0]
    ax.imshow(rgba, extent=extent, interpolation="nearest")


def _rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


def keypoints(ax, vis, hidden_end=None):
    """Visible tail (circle) / tip (triangle); hidden_end = (point, inner point) marks the chain end of a hidden endpoint."""
    import matplotlib.patheffects as pe
    halo = [pe.Stroke(linewidth=3, foreground="white"), pe.Normal()]
    if "tail" in vis:
        ax.plot(*vis["tail"], "o", ms=6.5, mfc="white", mec=INK, mew=1.6, zorder=6)
        ax.annotate("tail", vis["tail"], xytext=(5, 5), textcoords="offset points", fontsize=6.5, color=INK,
                    path_effects=halo, zorder=7)
    if "tip" in vis:
        ax.plot(*vis["tip"], "^", ms=7, mfc=INK, mec="white", mew=0.8, zorder=6)
        ax.annotate("tip", vis["tip"], xytext=(5, 5), textcoords="offset points", fontsize=6.5, color=INK,
                    path_effects=halo, zorder=7)
    if hidden_end is not None:                       # (point, its neighbour inside the shaft)
        q, _ = hidden_end
        ax.plot(*q, "s", ms=5.5, mfc="white", mec=INK2, mew=1.2, zorder=6)
        ax.annotate("hidden end", q, xytext=(0, 7), textcoords="offset points", fontsize=6.5, color=INK2,
                    ha="center", va="bottom", zorder=7)


def arrows_along(ax, pieces, every_px, color, scale=1.0):
    """Arrow heads along each piece, pointing along it (pieces ordered tail -> tip)."""
    for j, p in enumerate(pieces):
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        for t in np.arange(every_px / 2, s[-1] - 2, every_px):
            i = int(np.searchsorted(s, t))
            i = min(max(i, 1), len(p) - 1)
            a, b = p[i - 1], p[i]
            d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            ax.annotate("", xy=a + d * 4 * scale, xytext=a - d * 4 * scale,
                        arrowprops=dict(arrowstyle="-|>", color=color if isinstance(color, str) else color[j],
                                        lw=1.2, mutation_scale=9), zorder=5)


def hidden_end(P):
    """The chain end on the side of a hidden endpoint, with a point ~10 px inside (one visible endpoint)."""
    if "tip" not in P["vis"]:
        p = P["cut"][-1]
        return p[-1], p[max(len(p) - 1 - 10, 0)]
    if "tail" not in P["vis"]:
        p = P["cut"][0]
        return p[0], p[min(10, len(p) - 1)]
    return None


def gaps(ax, pieces, label=False):
    for p, q in zip(pieces[:-1], pieces[1:]):
        ax.plot([p[-1][0], q[0][0]], [p[-1][1], q[0][1]], ":", color=INK2, lw=1.1, zorder=4)
        if label:
            mid = (p[-1] + q[0]) / 2
            ax.annotate("gap", mid, xytext=(4, 2), textcoords="offset points", fontsize=6, color=INK2)


def fig_centerline(ann, P, item, scale, box, img, out, cl_sigma):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.75))
    titles = ["1  Mask and visible\nkeypoints", "2  Longest path per piece\n(side branches removed)",
              "3  Smoothed, chained\nby proximity", "4  Oriented by the visible\nendpoint, cut there",
              f"5  Centerline target\n(Gaussian, σ = {cl_sigma:g} px)"]
    hidden = hidden_end(P)

    ax = axes[0]
    ax.imshow(img)
    ov = np.zeros(P["mask"].shape + (4,))
    ov[P["mask"]] = [1, 1, 1, 0.35]
    ax.imshow(ov, interpolation="nearest")
    cnts, _ = cv2.findContours(P["mask"].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for c in cnts:
        c = np.vstack([c[:, 0], c[:1, 0]])
        ax.plot(c[:, 0], c[:, 1], "-", color="white", lw=0.8)
    keypoints(ax, P["vis"])

    ax = axes[1]
    show_mask(ax, P["mask"])
    ys, xs = np.nonzero(P["skel"])
    ax.plot(xs, ys, "s", ms=1.0, color=CUT_C, mew=0)
    ends = lambda q, c: min(np.linalg.norm(q[0] - c[0]) + np.linalg.norm(q[-1] - c[-1]),
                            np.linalg.norm(q[0] - c[-1]) + np.linalg.norm(q[-1] - c[0]))
    order = [int(np.argmin([ends(q, c) for c in P["chained"]])) for q in P["paths"]]   # smoothing keeps ends
    for q, j in zip(P["paths"], order):
        ax.plot(q[:, 0], q[:, 1], "-", color=PIECE_C[j % 4], lw=1.0)

    ax = axes[2]
    show_mask(ax, P["mask"])
    for j, p in enumerate(P["chained"]):
        ax.plot(p[:, 0], p[:, 1], "-", color=PIECE_C[j % 4], lw=1.8, solid_capstyle="round")
        mid = p[len(p) // 2]
        nrm = np.array([-(p[-1] - p[0])[1], (p[-1] - p[0])[0]]) / max(np.linalg.norm(p[-1] - p[0]), 1e-9)
        ax.annotate(str(j + 1), mid, xytext=(9 * nrm[0], -9 * nrm[1]), textcoords="offset points", fontsize=7,
                    color=INK, fontweight="bold", ha="center", va="center")
    gaps(ax, P["chained"])

    ax = axes[3]
    show_mask(ax, P["mask"])
    for r in P["removed"]:
        ax.plot(r[:, 0], r[:, 1], "-", color=CUT_C, lw=1.8)
    cols = [PIECE_C[(len(P["chained"]) - 1 - j if P["flipped"] else j) % 4] for j in range(len(P["cut"]))]
    for p, c in zip(P["cut"], cols):
        ax.plot(p[:, 0], p[:, 1], "-", color=c, lw=1.8, solid_capstyle="round")
    gaps(ax, P["cut"])
    arrows_along(ax, P["cut"], every_px=max(box[2] - box[0], 1) / 6, color=cols)
    keypoints(ax, P["vis"], hidden)

    ax = axes[4]
    heat = np.asarray(item["centerline_heatmap"])[0]
    H0, W0 = P["mask"].shape
    ext = (-0.5, W0 - 0.5, H0 - 0.5, -0.5)
    ax.imshow(heat, cmap="Blues", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    keypoints(ax, P["vis"])

    for ax, t in zip(axes, titles):
        frame_axes(ax, box)
        ax.set_title(t, fontsize=6.8, loc="left")
    fig.tight_layout(w_pad=0.4)
    save(fig, out, "fig_target_centerline")


def angle_rgb(tx, ty, w):
    """Unit vectors -> RGB (hue = angle, full saturation) where w, white elsewhere."""
    import matplotlib.colors as mc
    hue = (np.arctan2(-ty, tx) / (2 * np.pi)) % 1.0             # image y points down: counter-clockwise hue
    rgb = mc.hsv_to_rgb(np.stack([hue, np.full_like(hue, 0.85), np.full_like(hue, 0.9)], -1))
    rgb[~w] = 1.0
    return rgb


def fig_direction(P, item, box, out, band_px):
    import matplotlib.pyplot as plt
    tan = np.asarray(item["direction"])
    w = np.asarray(item["direction_weight"])[0] > 0
    mask768 = np.asarray(item["mask"])[0] > 0
    H0, W0 = P["mask"].shape
    ext = (-0.5, W0 - 0.5, H0 - 0.5, -0.5)
    hidden = hidden_end(P)

    fig, axes = plt.subplots(1, 3, figsize=(4.6, 1.85))
    titles = ["1  Ordered centerline\n(tail → tip)", "2  Direction target\n(unit tangent, hue = angle)",
              f"3  Direction loss applied\n(mask, ≤ {band_px:g} px from centerline)"]
    ax = axes[0]
    show_mask(ax, P["mask"])
    for p in P["cut"]:
        ax.plot(p[:, 0], p[:, 1], "-", color=INK, lw=1.4, solid_capstyle="round")
    arrows_along(ax, P["cut"], every_px=max(box[2] - box[0], 1) / 6, color=INK)
    keypoints(ax, P["vis"], hidden)

    ax = axes[1]
    show_mask(ax, mask768, extent=ext)
    ax.imshow(np.dstack([angle_rgb(tan[0], tan[1], w), w.astype(float)]), extent=ext, interpolation="nearest")
    ys, xs = np.nonzero(w)
    sc = W0 / w.shape[1]
    step = max(int((box[2] - box[0]) / sc / 14), 3)
    sel = ((xs % step) == 0) & ((ys % step) == 0)
    ax.quiver((xs[sel] + 0.5) * sc - 0.5, (ys[sel] + 0.5) * sc - 0.5, tan[0, ys[sel], xs[sel]],
              tan[1, ys[sel], xs[sel]], angles="xy", color=INK, width=0.008, headwidth=3.5, headlength=4,
              scale=1 / (step * sc * 0.9), scale_units="xy", zorder=5)
    # colour wheel key
    ins = ax.inset_axes([0.70, 0.02, 0.28, 0.28])
    g = np.linspace(-1, 1, 101)
    X, Y = np.meshgrid(g, g)
    R = np.hypot(X, Y)
    ins.imshow(np.dstack([angle_rgb(X, Y, (R <= 1) & (R >= 0.45)), ((R <= 1) & (R >= 0.45)).astype(float)]))
    ins.set_axis_off()

    ax = axes[2]
    show_mask(ax, mask768, extent=ext)
    wr = np.zeros(w.shape + (4,))
    wr[w] = list(_rgb(PIECE_C[0])) + [1.0]
    ax.imshow(wr, extent=ext, interpolation="nearest")
    for p in P["cut"]:
        ax.plot(p[:, 0], p[:, 1], "-", color="white", lw=0.6)

    for ax, t in zip(axes, titles):
        frame_axes(ax, box)
        ax.set_title(t, fontsize=6.8, loc="left")
    fig.tight_layout(w_pad=0.4)
    save(fig, out, "fig_target_direction")


def off_trunk(skel, lab, comp, path, branch_px):
    """Skeleton pixels of piece comp that are not on its longest path, split into side branches (8-connected
    runs reaching >= branch_px from the path, chessboard distance) and diagonal-step pixels (the rest: extra
    pixels next to the path where it steps diagonally). -> (path, branches, step, reach of each branch)."""
    from scipy import ndimage
    trunk = np.zeros_like(skel)
    q = path.astype(int)
    trunk[q[:, 1], q[:, 0]] = True
    off = skel & (lab == comp) & ~trunk
    d = ndimage.distance_transform_cdt(~trunk, metric="chessboard")
    n, cc = cv2.connectedComponents(off.astype(np.uint8), connectivity=8)
    reach = {k: int(d[cc == k].max()) for k in range(1, n)}
    keep = [k for k, r in reach.items() if r >= branch_px]
    branches = np.isin(cc, keep) if keep else np.zeros_like(off)
    return trunk, branches, off & ~branches, {k: reach[k] for k in keep}, cc


def spur_pieces(ds, remap, branch_px, min_trunk_px=40.0):
    """Every mask piece of the split with a side branch -> (reach px, dataset index, component), farthest first;
    longest paths shorter than min_trunk_px are skipped. Also prints how common side branches are."""
    out, frames, steps = [], [], []
    for i, ann in enumerate(ds.data):
        m, lab, skel, paths = trunks(load_mask(ann, remap))
        far, st = 0, 0
        for c, p in paths.items():
            _, _, step, reach, _ = off_trunk(skel, lab, c, p, branch_px)
            r = max(reach.values(), default=0)
            far, st = max(far, r), st + int(step.sum())
            if len(p) >= min_trunk_px and r:
                out.append((r, i, c))
        frames.append(far)
        steps.append(st)
    f = np.array(frames)
    print(f"side branches (reaching >= {branch_px} px from the longest path): {np.mean(f > 0):.1%} of {len(f)} "
          f"frames; diagonal-step pixels: {np.mean(np.array(steps) > 0):.1%} of frames")
    return sorted(out, reverse=True)


def fig_skeleton(ann, comp, remap, out, branch_px, zoom_px=48):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    m, lab, skel, paths = trunks(load_mask(ann, remap))
    piece = lab == comp
    p = paths[comp]
    trunk, branches, stray, reach, cc = off_trunk(skel, lab, comp, p, branch_px)
    k = max(reach, key=reach.get)
    by, bx = np.nonzero(cc == k)                                     # zoom on the farthest-reaching branch
    zh = max(zoom_px, 2 * max(np.ptp(bx), np.ptp(by)) + 12) / 2
    ys, xs = np.nonzero(piece)
    near = np.maximum(np.abs(xs - bx.mean()), np.abs(ys - by.mean())) <= zh    # centre on the mask around it
    zc = np.array([(xs[near].min() + xs[near].max()) / 2, (ys[near].min() + ys[near].max()) / 2])
    zbox = (zc[0] - zh, zc[1] - zh, zc[0] + zh, zc[1] + zh)
    lo = np.minimum([xs.min() - 8, ys.min() - 8], zbox[:2])
    hi = np.maximum([xs.max() + 8, ys.max() + 8], zbox[2:])
    c, half = (lo + hi) / 2, (hi - lo).max() / 2 + 1
    box = (c[0] - half, c[1] - half, c[0] + half, c[1] + half)

    def layer(ax, sel, color):
        rgba = np.zeros(sel.shape + (4,))
        rgba[sel] = list(_rgb(color)) + [1.0]
        ax.imshow(rgba, interpolation="nearest")

    fig, axes = plt.subplots(1, 3, figsize=(5.2, 2.1))
    titles = ["1  Mask piece", "2  Skeleton (thinning),\n    close-up", "3  Longest path kept,\n    side branches removed"]
    layer(axes[0], piece, "#bdbdbd")
    layer(axes[0], skel & piece, INK)
    axes[0].add_patch(Rectangle(zbox[:2], 2 * zh, 2 * zh, fill=False, ec=INK, lw=0.9))
    layer(axes[1], piece, MASK_C)
    layer(axes[1], skel & piece, INK)
    layer(axes[2], piece, MASK_C)
    layer(axes[2], trunk, PIECE_C[0])
    layer(axes[2], branches, SPUR_C)
    layer(axes[2], stray, CUT_C)
    hand = [Patch(color=PIECE_C[0], label="longest path"), Patch(color=SPUR_C, label="side branch")]
    if stray.any():
        hand.append(Patch(color=CUT_C, label="diagonal-step pixel"))
    axes[2].legend(handles=hand, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=6.3,
                   handlelength=1.0)
    for ax, t, b in zip(axes, titles, (box, zbox, zbox)):
        frame_axes(ax, b)
        ax.set_title(t, fontsize=6.8, loc="left")
    for ax in axes[1:]:
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(INK)
            sp.set_linewidth(0.9)
    fig.tight_layout(w_pad=0.4)
    save(fig, out, "fig_target_skeleton")
    return len(p), reach[k]


# ---- frame choice -------------------------------------------------------------------------------------
def candidates(ds, remap, smooth_px, n_pieces):
    out = []
    for i, ann in enumerate(ds.data):
        tv, pv = keypoint_validity(ann)
        if len(ann.get("centerline_pieces") or []) != n_pieces or tv + pv != 1:
            continue
        P = pipeline(ann, load_mask(ann, remap), smooth_px)
        if len(P["chained"]) != n_pieces:
            continue
        dev = match_px(P["cut"], ann["centerline_pieces"])
        out.append((not P["flipped"], dev, i, P))           # reversed chains first, then best match
    return sorted(out, key=lambda c: (c[0], c[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="config with the data paths and target settings")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--out", default="outputs/paper/targets")
    p.add_argument("--pieces", type=int, default=3, help="number of visible pieces of the candidate frames")
    p.add_argument("--pick", type=int, default=0, help="which candidate (0 = first)")
    p.add_argument("--smooth-px", type=int, default=3, help="as in sample_centerline_points.py")
    p.add_argument("--skel-pick", type=int, default=0, help="skeleton close-up: N-th piece by side-branch reach")
    p.add_argument("--branch-px", type=int, default=2,
                   help="off-path skeleton pixels reaching this far from the path are side branches (else diagonal steps)")
    p.add_argument("--margin", type=float, default=30.0, help="crop margin around the mask (native px)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()

    cfg = Config.load(a.config, ["shaft_fields=true"])
    ds = build_dataset(cfg, a.split, augment=False, poly_targets=True)
    cands = candidates(ds, cfg.path_remap, a.smooth_px, a.pieces)
    if not cands:
        sys.exit(f"no {a.split} frame with {a.pieces} pieces and one visible endpoint")
    for n, (notflip, dev, i, P) in enumerate(cands):
        print(f"  [{n}] index {i}: {'reversed' if not notflip else 'kept'} chain, "
              f"visible {'/'.join(P['vis'])}, re-run vs stored GT max {dev:.1f} px")
    _, dev, i, P = cands[a.pick]
    if dev > 3.0:
        print(f"warning: re-run pieces deviate {dev:.1f} px from the stored GT")
    ann = ds.data[i]
    item = ds[i]
    img = cv2.cvtColor(cv2.imread(remap_path(ann["frame_path"], cfg.path_remap)), cv2.COLOR_BGR2RGB)

    ys, xs = np.nonzero(P["mask"])
    pts = np.vstack([np.stack([xs, ys], 1)] + [q[None] for q in P["vis"].values()])
    c = (pts.min(0) + pts.max(0)) / 2
    half = np.ptp(pts, 0).max() / 2 + a.margin
    box = (c[0] - half, c[1] - half, c[0] + half, c[1] + half)
    scale = img.shape[1] / cfg.img_size

    fig_centerline(ann, P, item, scale, box, img, out, cfg.cl_sigma)
    fig_direction(P, item, box, out, cfg.dir_band_px)

    spurs = spur_pieces(ds, cfg.path_remap, a.branch_px)
    for n, (sp, j, c) in enumerate(spurs[:5]):
        print(f"  skeleton [{n}] index {j} piece {c}: side branch reaching {sp} px")
    sp, j, c = spurs[a.skel_pick]
    nt, ns = fig_skeleton(ds.data[j], c, cfg.path_remap, out, a.branch_px)
    print(f"skeleton close-up: dataset index {j}, longest path {nt} px, side branch shown reaches {ns} px")
    print(f"frame: candidate {a.pick} (dataset index {i}), chain {'reversed' if P['flipped'] else 'kept'}, "
          f"{len(P['chained'])} pieces; targets at {cfg.img_size} px (σ, band in those px)")


if __name__ == "__main__":
    main()
