"""
Multi-seed paper figures (companion of scripts/paper_seed_stats.py; styling from scripts/paper_figures.py).

Writes to --out (.pdf and .png):
  fig_per_video     curve F1@5 per test video: seed mean (dot) and range over seeds (bar); videos are numbered,
                    not named, ordered by our seed mean
  fig_f1_box        per method, box over the 9 test videos, one jittered dot per video (seed mean): curve F1@5
                    (left), turning-angle error (middle) and wiggle (right), methods grouped by order source
  fig_orientation   % of frames with a reversed tail-to-tip order, by GT endpoint visibility: seed mean,
                    each seed, 95 % CI of the two-level bootstrap (videos paired, seeds within each run)
  fig_shape         per-frame turn error and wiggle, frames of all seeds pooled; diamonds: per-seed means
  fig_examples      frames picked by fixed rules on seed-averaged per-frame metrics; each method is shown with
                    its most representative seed on that frame (the seed closest to the method's seed mean of
                    the row's metric); needs --config with the data paths
  fig_reversals     frames where some method reverses the tail-to-tip order, both endpoints visible | one hidden
  fig_random        one frame drawn at random from every test video, each method at its median seed
                    (both: the K decoded points coloured light -> dark from tail to tip; needs --config)

    uv run python scripts/paper_seed_figures.py --split test --out outputs/paper/seeds \
        --config configs/local/polyline768.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_polyline_val import COUNTS, metrics  # noqa: E402
from paper_figures import AXIS, INK, INK2, ci, parse_pts, save, shaft_counts, style  # noqa: E402
from paper_seed_stats import ENTRIES, HBoot, load  # noqa: E402

MAIN4 = ["E1:poly", "baseline:post", "nnunet:post", "hrnet:poly"]           # example-frame columns
# method groups by where the tail-to-tip order comes from, as in the paper's baseline paragraph (rows of fig_f1_box)
GROUPS = [("Order from the direction field", ["E1:poly"]),
          ("Order from detected endpoints", ["baseline:post", "nnunet:post", "transunet:post", "sam:post"]),
          ("Order from the keypoint index", ["hrnet:poly", "midpose:poly"])]
MAIN = [e for _, g in GROUPS for e in g]                                         # other figures (when present)
LABEL = {"E1:poly": "Ours (field oriented)", "baseline:post": "Ours w/o Field Head", "E1:post": "Ours (field head unused)", "nnunet:post": "nnU-Net", "hrnet:poly": "HRNet-W32",
         "midpose:poly": "MID-POSE", "transunet:post": "TransUNet", "sam:post": "SAM"}


def lab(e):
    return LABEL.get(e, ENTRIES[e][2])


def col(e, d, k):
    return d[f"{ENTRIES[e][1]}{k}"]


# ---- per video ------------------------------------------------------------------------------------------
def video_f1(data, e, videos, tols) -> np.ndarray:
    """Curve F1@5 per seed and test video, [S, V] (frames pooled within the video)."""
    per = [shaft_counts(d, ENTRIES[e][1], videos, tols) for d in data[e].values()]
    return np.array([c[:, COUNTS.index("f1a")] / c[:, COUNTS.index("n")] for c in per])


def video_mean(data, e, k, videos) -> np.ndarray:
    """Per-frame metric k averaged over the valid frames of every test video, per seed: [S, V]."""
    return np.array([col(e, d, k)[col(e, d, "valid") == 1].groupby(d.seq[col(e, d, "valid") == 1]).mean()
                     .reindex(videos).to_numpy() for d in data[e].values()])


def fig_f1_box(data, entries, videos, tols, out):
    """Per test video (seed mean, one dot per video), one row per method, methods grouped as in GROUPS: curve F1@5,
    turning-angle error and wiggle (excess turning; 0 for the image of a rigid circular needle)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator
    # row layout: a header row before every named group; methods not in GROUPS go last
    grouped = [e for _, g in GROUPS for e in g]
    groups = [(t, [e for e in g if e in entries]) for t, g in GROUPS] + [(None, [e for e in entries if e not in grouped])]
    rows, heads, seps, y = {}, [], [], 0.0
    for t, g in groups:
        if not g:
            continue
        if rows:
            y += 0.5
            seps.append(y)
        if t:
            y += 0.5
            heads.append((t, y))
        for k, e in enumerate(g):
            y += 0.75 if (t and k == 0) else (0.5 if k == 0 and not rows else 0.9)
            rows[e] = y
    panels = [("Curve F1 @5 px", {e: video_f1(data, e, videos, tols).mean(0) for e in entries}, "lin"),
              ("Turning-angle error (°)", {e: video_mean(data, e, "turn_err_deg", videos).mean(0) for e in entries},
               "lin"),
              ("Wiggle (°)", {e: video_mean(data, e, "wiggle_deg", videos).mean(0) for e in entries}, "log")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 0.3 * y + 0.85), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (xl, vals, scale) in zip(axes, panels):
        pos = [rows[e] for e in vals]
        bp = ax.boxplot(list(vals.values()), positions=pos, vert=False, whis=(0, 100), showfliers=False,
                        widths=0.55, patch_artist=True, medianprops=dict(color=INK, lw=1.4))
        for patch, e in zip(bp["boxes"], vals):
            patch.set(facecolor=ENTRIES[e][3], edgecolor="white", alpha=0.35)
        for wk in bp["whiskers"] + bp["caps"]:
            wk.set(color=INK2, lw=1)
        for p, (e, x) in zip(pos, vals.items()):
            ax.plot(x, p + rng.uniform(-0.17, 0.17, len(x)), "o", ms=3.6, mfc=ENTRIES[e][3], mec="white", mew=0.5,
                    zorder=5)
        for yy in seps:
            ax.axhline(yy, color=AXIS, lw=0.8)
        if scale == "log":
            ax.set_xscale("log")
            allv = np.concatenate(list(vals.values()))
            lo, hi = np.nanmin(allv), np.nanmax(allv)
            ticks = [t for t in (1, 3, 10, 30, 100, 300) if lo / 1.3 <= t <= hi * 1.3]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([str(t) for t in ticks])
        else:
            ax.set_xlim(left=0 if "error" in xl else None)
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(list(rows.values()), [lab(e) for e in rows], fontsize=7)
    for t, yy in heads:
        axes[0].annotate(t, xy=(0, yy), xycoords=("axes fraction", "data"), xytext=(-4, 0), textcoords="offset points",
                         ha="right", va="center", fontsize=7, style="italic", fontweight="semibold", color=INK)
    axes[0].set_ylim(y + 0.6, 0.4)
    fig.text(0.99, 0.005, "one dot per test video (mean over seeds); higher F1 and lower errors are better",
             ha="right", fontsize=6, color=INK2)
    fig.tight_layout(w_pad=1.0, rect=(0, 0.03, 1, 1))
    save(fig, out, "fig_f1_box")


def fig_per_video(data, entries, videos, tols, out):
    import matplotlib.pyplot as plt
    f1 = {e: video_f1(data, e, videos, tols) for e in entries}
    n = next(iter(data[entries[0]].values())).groupby("seq").size().reindex(videos).to_numpy()
    order = np.argsort(-f1[entries[0]].mean(0))
    fig, ax = plt.subplots(figsize=(5.2, 2.1))
    w = 0.62 / len(entries)
    for i, e in enumerate(entries):
        x = np.arange(len(videos)) + (i - (len(entries) - 1) / 2) * w
        v = f1[e][:, order]
        if len(v) > 1:
            ax.vlines(x, v.min(0), v.max(0), color=ENTRIES[e][3], lw=1.6, alpha=0.9)
        ax.plot(x, v.mean(0), "o", ms=5.5 if i == 0 else 4.8, mfc=ENTRIES[e][3], mec="white", mew=0.8,
                label=lab(e) + ("" if len(v) > 1 else " (1 run)"), zorder=10 - i)
    ax.set_xticks(range(len(videos)), [f"V{k + 1}\n{n[j]}" for k, j in enumerate(order)])
    ax.set_xlabel("Test video (frames)", fontsize=7.5)
    ax.set_ylabel("Curve F1 @5 px")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2 if len(entries) <= 4 else 3, frameon=False, handletextpad=0.1,
              columnspacing=1.2, fontsize=7)
    save(fig, out, "fig_per_video")


# ---- orientation ----------------------------------------------------------------------------------------
def fig_orientation(data, entries, videos, tols, boot, out):
    import matplotlib.pyplot as plt
    ref_df = next(iter(data[entries[0]].values()))
    nvis = (ref_df.tail_visible.astype(int) + ref_df.tip_visible.astype(int)).to_numpy()
    groups = [("Both endpoints visible", nvis == 2), ("One endpoint hidden", nvis == 1)]  # titles: 2 lines
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 0.32 * len(entries) + 0.75), sharey=True)
    for ax, (g, m) in zip(axes, groups):
        for r, e in enumerate(entries):
            C = np.stack([shaft_counts(d, ENTRIES[e][1], videos, tols, rows=m) for d in data[e].values()])
            per = [100 * metrics(c.sum(0), tols)["order_flip_rate"] for c in C]
            lo, hi = (100 * v for v in ci(boot(ENTRIES[e][0], C, lambda c: metrics(c, tols))["order_flip_rate"]))
            c_ = ENTRIES[e][3]
            ax.plot([lo, hi], [r, r], color=c_, lw=1.8, solid_capstyle="round", alpha=0.55)
            if len(per) > 1:
                ax.plot(per, [r] * len(per), "|", ms=7, mew=1.4, color=c_)
            ax.plot(np.mean(per), r, "o", ms=6, mfc=c_, mec="white", mew=0.9, zorder=5)
            cnt = " / ".join(str(int((col(e, d, "order_flip")[m] == 1).sum())) for d in data[e].values())
            ax.text(1.02, r, cnt, transform=ax.get_yaxis_transform(), va="center", fontsize=6.5, color=INK2)
        ax.set_title(f"{g}\n(n = {int(m.sum()):,} frames)", loc="left")
        ax.set_xlabel("Frames with reversed order (%)")
        ax.set_xlim(left=-0.15)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(entries)), [lab(e) for e in entries])
    axes[0].invert_yaxis()
    fig.text(0.99, 0.005, "dot: mean over seeds; ticks: single seeds; bar: 95 % CI; right: reversed frames per seed",
             ha="right", fontsize=6, color=INK2)
    fig.tight_layout(w_pad=3.0, rect=(0, 0.03, 1, 1))
    save(fig, out, "fig_orientation")


# ---- shape ----------------------------------------------------------------------------------------------
def fig_shape(data, entries, out):
    import matplotlib.pyplot as plt
    ref_df = next(iter(data[entries[0]].values()))
    gt_w = ref_df.loc[ref_df.poly_valid == 1, "poly_wiggle_gt_deg"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 0.33 * len(entries) + 0.8), sharey=True)
    for ax, (k, xl) in zip(axes, (("turn_err_deg", "Turning-angle error per frame (°)"),
                                  ("wiggle_deg", "Wiggle per frame (°)"))):
        vals, means = [], []
        for e in entries:
            per = [col(e, d, k)[col(e, d, "valid") == 1].dropna() for d in data[e].values()]
            vals.append(pd.concat(per).to_numpy())
            means.append([p.mean() for p in per])
        bp = ax.boxplot(vals, vert=False, whis=(5, 95), showfliers=False, widths=0.55, patch_artist=True,
                        medianprops=dict(color=INK, lw=1.3))
        for patch, e in zip(bp["boxes"], entries):
            patch.set(facecolor=ENTRIES[e][3], edgecolor="white", alpha=0.8)
        for wk in bp["whiskers"] + bp["caps"]:
            wk.set(color=INK2, lw=1)
        for r, (e, mm) in enumerate(zip(entries, means), start=1):
            ax.plot(mm, [r] * len(mm), "D", ms=3.6, mfc="white", mec=INK, mew=0.9, zorder=6)
        if k == "wiggle_deg":
            ax.axvline(gt_w, color=INK, lw=1, ls="--")
            ax.text(gt_w, 0.35, f" Annotation mean {gt_w:.1f}°", fontsize=6.5, color=INK, va="bottom")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(left=0)
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(1, len(entries) + 1), [lab(e) for e in entries])
    axes[0].set_ylim(len(entries) + 0.6, 0.3)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig_shape")


def draw_order(ax, P, brk, color, edge):
    """The polyline in the method colour (cut at breaks), then its K points coloured by index, light (point 1,
    tail end) -> dark (point K, tip end)."""
    import matplotlib.patheffects as pe
    cut = np.flatnonzero(np.asarray(brk, bool)) + 1
    for piece in np.split(np.arange(len(P)), cut):
        ax.plot(P[piece, 0], P[piece, 1], "-", color=color, lw=1.4, solid_capstyle="round",
                path_effects=[pe.Stroke(linewidth=2.5, foreground=edge), pe.Normal()], zorder=5)
    ax.scatter(P[:, 0], P[:, 1], s=7.5, c=order_colors(len(P)), edgecolors="white", linewidths=0.35, zorder=6)


def draw_endpoints(ax, tail, tip, color):
    """Visible tail (hollow square) and tip (star); None = not visible / not predicted."""
    import matplotlib.patheffects as pe
    if tail is not None:
        ax.plot(*tail, "s", ms=4.6, mfc="none", mec=color, mew=1.3, zorder=8,
                path_effects=[pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()])
    if tip is not None:
        ax.plot(*tip, "*", ms=8, mfc=color, mec="white", mew=0.6, zorder=8)


def endpoint_dets(d, i):
    """A method's own tail / tip detections on frame i (its endpoint heatmaps, where predicted present)."""
    return [np.array([d[f"{nm}_pred_x"].iloc[i], d[f"{nm}_pred_y"].iloc[i]]) if d[f"{nm}_present"].iloc[i] == 1
            else None for nm in ("tail", "tip")]


def order_legend(fig, x, y, K):
    """Legend: the point-order ramp, tail square, tip star."""
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerBase

    class OrderDots(HandlerBase):                           # a row of dots on the ramp
        def create_artists(self, legend, orig, x0, y0, width, height, fontsize, trans):
            xs = x0 + np.linspace(0.08, 0.92, 6) * width
            ln = plt.Line2D([xs[0], xs[-1]], [y0 + height / 2] * 2, color=INK2, lw=1.2, transform=trans)
            return [ln] + [plt.Line2D([q], [y0 + height / 2], lw=0, marker="o", ms=3.4, mfc=cc, mec="white",
                                      mew=0.35, transform=trans) for q, cc in zip(xs, order_colors(6))]
    L2 = plt.Line2D
    dots = L2([], [], color=INK)
    handles = [dots, L2([], [], color=INK, lw=0, marker="s", ms=4.6, mfc="none", mec=INK, mew=1.3),
               L2([], [], color=INK, lw=0, marker="*", ms=8, mfc=INK, mec="white", mew=0.6)]
    fig.legend(handles, [f"decoded points 1 \u2192 {K} (tail \u2192 tip)", "tail", "tip"], loc="center left",
               bbox_to_anchor=(x, y), ncol=3, frameon=False, fontsize=6.5, handletextpad=0.4, columnspacing=1.4,
               borderaxespad=0, handler_map={dots: OrderDots()}, handlelength=3.2)



# ---- examples -------------------------------------------------------------------------------------------
def seed_stack(data, e, k):
    return pd.DataFrame({s: col(e, d, k).astype(float) for s, d in data[e].items()})   # frames x seeds


def pick_examples(data):
    """Rules on seed-averaged per-frame metrics: (a) one endpoint hidden, mask baseline reversed in the most
    seeds and ours in none (ties: higher baseline F1); (b) 2+ GT pieces, largest gap to nnU-Net; (c) HRNet's
    largest off-shaft length; (d) our lowest curve F1."""
    ref = next(iter(data["E1:poly"].values()))
    one = ((ref.tail_visible.astype(int) + ref.tip_visible.astype(int)) == 1).to_numpy()
    f1 = {e: seed_stack(data, e, "curve_f1@5").mean(1) for e in data}
    picks = []
    bflip = seed_stack(data, "baseline:post", "order_flip").fillna(0).sum(1)
    oflip = seed_stack(data, "E1:poly", "order_flip").fillna(0).sum(1)
    score = np.where(one & (oflip == 0) & (bflip > 0), bflip + 0.5 * f1["baseline:post"], -np.inf)
    picks.append((int(np.argmax(score)), "order_flip", "(a) Ours w/o Field\nHead reversed, one\nendpoint hidden"))
    if "nnunet:post" in data:
        gap = (f1["E1:poly"] - f1["nnunet:post"]).to_numpy().copy()
        gap[ref.poly_n_pieces_gt.to_numpy() < 2] = -np.inf
        picks.append((int(np.argmax(gap)), "curve_f1@5", "(b) Occluded shaft,\nlargest gap\nto nnU-Net"))
    if "hrnet:poly" in data:
        fp = seed_stack(data, "hrnet:poly", "fp_len_px").mean(1).to_numpy().copy()
        picks.append((int(np.nanargmax(fp)), "fp_len_px", "(c) HRNet-W32\nworst frame"))
    picks.append((int(np.argmin(f1["E1:poly"].to_numpy())), "curve_f1@5", "(d) Our\nworst frame"))
    return picks


def representative(data, e, i, k):
    v = seed_stack(data, e, k).iloc[i]
    v = v.fillna(0) if k == "order_flip" else v
    return int((v - v.mean()).abs().idxmin())


def fig_examples(data, cfg_path, split, out, cols):
    import matplotlib.pyplot as plt

    from curved_needle_tracking.config import Config
    from curved_needle_tracking.dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataset
    cfg = Config.load(cfg_path, [])
    ds = build_dataset(cfg, split, augment=False, poly_targets=True)
    ref = next(iter(data["E1:poly"].values()))
    picks = pick_examples(data)
    fig, axes = plt.subplots(len(picks), len(cols) + 1, figsize=(6.5, 1.35 * len(picks) + 0.35))
    for r, (i, k, why) in enumerate(picks):
        item = ds[int(ref.idx[i])]
        img = np.asarray(item["image"], np.float32).transpose(1, 2, 0) * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
        G, gb = np.asarray(item["poly_points"]), np.asarray(item["poly_breaks"]) > 0.5
        ann = ds.data[int(ref.idx[i])]
        assert (ann["video_name"], int(ann["frame_id"])) == (ref.seq[i], int(ref.frame[i])), "dataset order differs"
        shown = {}
        for e in cols:
            s = representative(data, e, i, k)
            d = data[e][s]
            shown[e] = (s, parse_pts(col(e, d, "pts")[i]),
                        np.array([c == "1" for c in str(col(e, d, "breaks")[i]).zfill(len(G) - 1)]),
                        col(e, d, "curve_f1@5")[i], col(e, d, "order_flip")[i] == 1)
        degenerate = lambda P: np.ptp(P, 0).max() < 1e-6
        P0 = shown["E1:poly"][1]
        allp = np.vstack([G] + ([] if degenerate(P0) else [P0]))
        c, half = allp.mean(0), max(70, 0.6 * np.ptp(allp, 0).max() + 25)
        for j, ax in enumerate(axes[r]):
            ax.imshow(np.clip(img, 0, 1))
            if j == 0:
                draw_order(ax, G, gb, "white", INK)
                draw_endpoints(ax, G[0] if ref.tail_visible[i] else None, G[-1] if ref.tip_visible[i] else None, INK)
                ax.set_ylabel(why, fontsize=6.5, color=INK, rotation=0, ha="right", va="center", labelpad=4)
            else:
                e = cols[j - 1]
                s, P, b, f1, flip = shown[e]
                if degenerate(P):
                    ax.text(0.5, 0.88, "no body\ndetected", transform=ax.transAxes, ha="center", va="top",
                            fontsize=7, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85))
                else:
                    draw_order(ax, P, b, ENTRIES[e][3], "white")
                draw_endpoints(ax, *endpoint_dets(data[e][s], i), ENTRIES[e][3])
                ax.text(0.03, 0.03, f"F1 {f1:.2f}" + ("  reversed" if flip else ""), transform=ax.transAxes,
                        fontsize=6, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
            ax.set_xlim(c[0] - half, c[0] + half)
            ax.set_ylim(c[1] + half, c[1] - half)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title("Annotation" if j == 0 else lab(cols[j - 1]).replace(" + ", " +\n").replace(" (", "\n(")
                             .replace("HRNet-W32 ", "HRNet-W32\n"), fontsize=6.5)
        print(f"row {why!r}: frame {i}, seeds shown " + ", ".join(f"{e}={shown[e][0]}" for e in cols))
    fig.tight_layout(w_pad=0.3, h_pad=0.3, rect=(0, 0.045, 1, 1))
    order_legend(fig, 0.2, 0.022, len(G))
    save(fig, out, "fig_examples")


# ---- tail-to-tip reversals ------------------------------------------------------------------------------
def pick_reversals(data, cols, n_per_case=5, per_video=2, min_gap=40, min_chord_px=80.0):
    """Frames with a reversed order, per GT visibility case (both endpoints visible / one hidden). Candidates:
    frames where some method reverses the order in >= 1 seed; ranked by the number of methods that do, then by
    the number of reversing (method, seed) pairs; at most per_video frames per video, min_gap frame numbers
    apart, and GT ends at least min_chord_px apart (so the order is readable). A frame where our method
    reverses in any seed is always included."""
    ref = next(iter(data[cols[0]].values()))
    nvis = (ref.tail_visible.astype(int) + ref.tip_visible.astype(int)).to_numpy()
    flips = {e: seed_stack(data, e, "order_flip").fillna(0).sum(1).to_numpy() for e in cols}
    n_methods = sum((flips[e] > 0).astype(int) for e in cols)
    n_pairs = sum(flips[e] for e in cols)
    picks = {}
    for k in (2, 1):
        chord = np.hypot(ref.poly_gK_x - ref.poly_g0_x, ref.poly_gK_y - ref.poly_g0_y).to_numpy()
        cand = np.flatnonzero((nvis == k) & (n_methods > 0) & (chord >= min_chord_px))
        forced = [i for i in np.flatnonzero((nvis == k) & (flips[cols[0]] > 0))]
        order = forced + sorted(set(cand) - set(forced), key=lambda i: (-n_methods[i], -n_pairs[i], i))
        chosen = []
        for i in order:
            same = [j for j in chosen if ref.seq.iloc[j] == ref.seq.iloc[i]]
            if len(same) >= per_video or any(abs(int(ref.frame.iloc[j]) - int(ref.frame.iloc[i])) < min_gap
                                             for j in same):
                continue
            chosen.append(i)
            if len(chosen) == n_per_case:
                break
        picks[k] = sorted(chosen, key=lambda i: (ref.seq.iloc[i], int(ref.frame.iloc[i])))
    return picks, flips


def pick_random(data, n_per_video=1, rng_seed=0):
    """Test frames drawn uniformly at random, n_per_video from every test video (fixed RNG seed)."""
    ref = next(iter(data["E1:poly"].values()))
    rng = np.random.default_rng(rng_seed)
    return {v: sorted(rng.choice(np.flatnonzero((ref.seq == v).to_numpy()), n_per_video, replace=False).tolist())
            for v in sorted(ref.seq.unique())}


def median_seed(data, e):
    """The method's seed with the median mean per-frame curve F1@5 over the split."""
    m = seed_stack(data, e, "curve_f1@5").mean(0).sort_values()
    return int(m.index[len(m) // 2])


ORDER_RAMP = ("#bcbddc", "#3f007d")      # one-hue purple ramp: point 1 (tail end) light -> point K (tip end) dark


def order_colors(n):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("order", ORDER_RAMP)(np.linspace(0, 1, n))


def fig_panels(data, cfg_path, split, out, cols, frames, groups, seed_of, tag_of, tag_legend, name, col_titles=None):
    """Rows: GT and the methods; columns: frames, in groups separated by a gap. Every panel draws the K decoded
    shaft points (dots, coloured light -> dark from point 1 to point K, i.e. tail -> tip) on the polyline (line,
    one colour per method, cut at predicted breaks); hollow squares / stars mark the visible tail / tip (GT row)
    or each method's own tail / tip detections (its endpoint heatmaps, where predicted present; HRNet has none).
    frames: [(group key, frame index)]; groups: [(group key, header or None)]; seed_of(e, i) -> seed shown;
    tag_of(e, i, s) -> panel tag or None; tag_legend: (sample tag, explanation) or None."""
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    from curved_needle_tracking.config import Config
    from curved_needle_tracking.dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataset
    cfg = Config.load(cfg_path, [])
    ds = build_dataset(cfg, split, augment=False, poly_targets=True)
    ref = next(iter(data[cols[0]].values()))
    keys = [g for g, _ in groups]
    nc, nr = len(frames), len(cols) + 1
    gap = 0.25 if len(groups) > 1 else 0.0                  # gap between groups, in panel widths
    head = 0.45 if any(t for _, t in groups) or col_titles else 0.12
    fig = plt.figure(figsize=(7.16, 7.16 * nr / (nc + gap * (len(groups) - 1)) + head + 0.42))
    W = 1 / (nc + gap * (len(groups) - 1))
    top = 1 - head / fig.get_figheight()
    bot = 0.42 / fig.get_figheight()                        # legend band
    H = (top - bot) / nr

    x_of, c_all, n_tags = {}, 0, 0
    for g in keys:
        for c, (k, i) in enumerate([f for f in frames if f[0] == g]):
            x_of[(k, i)] = (c_all + c + gap * keys.index(g)) * W
        c_all += sum(f[0] == g for f in frames)
    for c, (k, i) in enumerate(frames):
        item = ds[int(ref.idx.iloc[i])]
        ann = ds.data[int(ref.idx.iloc[i])]
        assert (ann["video_name"], int(ann["frame_id"])) == (ref.seq.iloc[i], int(ref.frame.iloc[i])), "order"
        img = np.asarray(item["image"], np.float32).transpose(1, 2, 0) * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
        G, gb = np.asarray(item["poly_points"]), np.asarray(item["poly_breaks"]) > 0.5
        shown = {}
        for e in cols:
            s = seed_of(e, i)
            d = data[e][s]
            P = parse_pts(col(e, d, "pts").iloc[i])
            b = np.array([q == "1" for q in str(col(e, d, "breaks").iloc[i]).zfill(len(G) - 1)])
            kp = endpoint_dets(d, i)
            shown[e] = (P, b, tag_of(e, i, s), np.ptp(P, 0).max() < 1e-6, kp, s)
        # crop: centred on the GT; predictions may widen it to at most 1.6x the GT crop
        ctr = (G.min(0) + G.max(0)) / 2
        h_gt = max(40, 0.5 * np.ptp(G, 0).max() + 22)
        allp = np.vstack([G] + [v[0] for v in shown.values() if not v[3]]
                         + [q[None] for v in shown.values() for q in v[4] if q is not None])
        half = float(np.clip(np.abs(allp - ctr).max() + 14, h_gt, 1.6 * h_gt))
        x0 = x_of[(k, i)]
        for r in range(nr):
            ax = fig.add_axes([x0 + 0.004, top - (r + 1) * H + 0.004 * H / (top / nr), W - 0.008,
                               H - 0.008 * H / (top / nr)])
            ax.imshow(np.clip(img, 0, 1))
            if r == 0:
                gt_kp = (G[0] if ref.tail_visible.iloc[i] else None, G[-1] if ref.tip_visible.iloc[i] else None)
                draw_order(ax, G, gb, "white", INK)
                draw_endpoints(ax, *gt_kp, INK)
                if col_titles:
                    ax.set_title(col_titles[c], fontsize=6.5, color=INK, pad=2)
            else:
                e = cols[r - 1]
                P, b, tag, degen, kp, _ = shown[e]
                draw_endpoints(ax, kp[0], kp[1], ENTRIES[e][3])
                if degen:
                    ax.text(0.5, 0.95, "no body", transform=ax.transAxes, ha="center", va="top", fontsize=5.5,
                            color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
                else:
                    draw_order(ax, P, b, ENTRIES[e][3], "white")
                if tag:                      # in the corner whose tag box covers the fewest drawn points
                    dense = lambda Q: np.vstack([np.linspace(a, b, 8) for a, b in zip(Q[:-1], Q[1:])]) if len(Q) > 1 else Q
                    pts = np.vstack(([dense(P)] if not degen else []) + [dense(G)] + [q[None] for q in kp if q is not None])
                    ax_xy = np.stack([(pts[:, 0] - ctr[0] + half) / (2 * half), (ctr[1] + half - pts[:, 1]) / (2 * half)], 1)
                    tw, th = 0.055 * len(tag) + 0.04, 0.16
                    corners = [(0.03, 0.03, "left", "bottom"), (0.97, 0.03, "right", "bottom"),
                               (0.03, 0.97, "left", "top"), (0.97, 0.97, "right", "top")]

                    def covered(cx, cy, ha, va):
                        xa = cx if ha == "left" else cx - tw
                        yb = cy if va == "bottom" else cy - th
                        inside = (ax_xy[:, 0] > xa - 0.04) & (ax_xy[:, 0] < xa + tw + 0.04) & \
                                 (ax_xy[:, 1] > yb - 0.04) & (ax_xy[:, 1] < yb + th + 0.04)
                        return inside.sum()
                    cx, cy, ha, va = min(corners, key=lambda t: covered(*t))
                    n_tags += 1
                    ax.text(cx, cy, tag, transform=ax.transAxes, fontsize=5.2, ha=ha, va=va, color=INK,
                            bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.8), zorder=9)
            ax.set_xlim(ctr[0] - half, ctr[0] + half)
            ax.set_ylim(ctr[1] + half, ctr[1] - half)
            ax.set_axis_off()
            if c == 0:
                lname = "Annotation" if r == 0 else lab(cols[r - 1]).replace(" + ", " +\n").replace(" (", "\n(") \
                    .replace("HRNet-W32 ", "HRNet-W32\n")
                fig.text(x0 - 0.006, top - (r + 0.5) * H, lname, ha="right", va="center", fontsize=6, color=INK)
        print(f"column {c + 1}: group {k}, frame {i}, seeds " + ", ".join(f"{e}={shown[e][5]}" for e in cols)
              + "; tags " + ", ".join(f"{e}={shown[e][2]}" for e in cols if shown[e][2]))
    for g, title in groups:
        if not title:
            continue
        xs = [x_of[f] for f in frames if f[0] == g]
        a, b = min(xs), max(xs) + W
        y = top + 0.006
        fig.text((a + b) / 2, y, title, ha="center", va="bottom", fontsize=7.5, color=INK)
        fig.add_artist(plt.Line2D([a + 0.01, b - 0.01], [y - 0.003] * 2, color=INK2, lw=0.8))

    y_leg = bot * 0.45
    order_legend(fig, 0.0, y_leg, len(G))
    if tag_legend and n_tags:
        fig.text(0.585, y_leg, tag_legend[0], ha="left", va="center", fontsize=5.6, color=INK,
                 bbox=dict(fc="white", ec=AXIS, lw=0.6, pad=1.2))
        fig.text(0.585 + 0.0055 * len(tag_legend[0]) + 0.014, y_leg, tag_legend[1], ha="left", va="center",
                 fontsize=6.5, color=INK, linespacing=1.2)
    save(fig, out, name)


def fig_reversals(data, cfg_path, split, out, cols):
    """Frames where some method reverses the order (pick_reversals), both endpoints visible | one hidden. Each method
    is shown with a seed in which it reverses the frame if there is one (the one with the highest curve F1), else
    its most representative seed by curve F1; the tag gives the number of reversing seeds."""
    picks, _ = pick_reversals(data, cols)
    n_seeds = len(data[cols[0]])

    def seed_of(e, i):
        fl = seed_stack(data, e, "order_flip").iloc[i]
        f1 = seed_stack(data, e, "curve_f1@5").iloc[i]
        rev = [s for s in fl.index if fl[s] == 1]
        return max(rev, key=lambda q: f1[q]) if rev else representative(data, e, i, "curve_f1@5")

    def tag_of(e, i, s):
        n = int((seed_stack(data, e, "order_flip").iloc[i] == 1).sum())
        return f"reversed {n}/{n_seeds}" if n else None
    fig_panels(data, cfg_path, split, out, cols, [(2, i) for i in picks[2]] + [(1, i) for i in picks[1]],
               [(2, "Both endpoints visible"), (1, "One endpoint hidden")], seed_of, tag_of,
               (f"reversed k/{n_seeds}", f"order reversed in k of the {n_seeds} training seeds\n"
                                         "(the panel shows one of them)"), "fig_reversals")


def fig_random(data, cfg_path, split, out, cols, videos, tols, rng_seed=0):
    """One test frame drawn at random from every test video (columns numbered V1.. as in fig_per_video); every
    method is shown with one fixed seed, its median seed by mean per-frame curve F1@5."""
    f1 = video_f1(data, cols[0], videos, tols).mean(0)
    vnum = {videos[j]: k + 1 for k, j in enumerate(np.argsort(-f1))}
    picks = pick_random(data, rng_seed=rng_seed)
    frames = sorted(((0, i) for v, ii in picks.items() for i in ii),
                    key=lambda f: vnum[next(iter(data[cols[0]].values())).seq.iloc[f[1]]])
    ref = next(iter(data[cols[0]].values()))
    seeds = {e: median_seed(data, e) for e in cols}
    print("random frames:", [(f"V{vnum[ref.seq.iloc[i]]}", i) for _, i in frames], "seeds:", seeds)
    fig_panels(data, cfg_path, split, out, cols, frames, [(0, None)], lambda e, i: seeds[e],
               lambda e, i, s: "reversed" if col(e, data[e][s], "order_flip").iloc[i] == 1 else None,
               ("reversed", "tail → tip order reversed"), "fig_random",
               col_titles=[f"V{vnum[ref.seq.iloc[i]]}" for _, i in frames])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="outputs/polyline")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--seeds", nargs="+", type=int, default=[29, 42, 127])
    p.add_argument("--out", default="outputs/paper/seeds")
    p.add_argument("--boot", type=int, default=5000)
    p.add_argument("--tols", nargs=2, type=float, default=[5.0, 10.0])
    p.add_argument("--config", default=None, help="config with the data paths, for fig_examples / fig_reversals")
    p.add_argument("--only", nargs="+", default=None,
                   help="draw only these figures (per_video f1_box orientation shape examples reversals random)")
    p.add_argument("--random-seed", type=int, default=0, help="RNG seed of the frames in fig_random")
    a = p.parse_args()
    out, tols = Path(a.out), a.tols
    out.mkdir(parents=True, exist_ok=True)
    style()
    want = MAIN + ["E1:post", "E1raw:poly"]
    data = load(Path(a.root), a.split, a.seeds, want)
    ref_df = next(iter(data["E1:poly"].values()))
    videos = pd.Index(sorted(ref_df.seq.unique()))
    boot = HBoot(len(videos), a.boot)
    main4, main = [e for e in MAIN4 if e in data], [e for e in MAIN if e in data]
    do = lambda name: a.only is None or name in a.only
    if do("per_video"):
        fig_per_video(data, main, videos, tols, out)
    if do("f1_box"):
        fig_f1_box(data, main, videos, tols, out)
    if do("orientation"):
        fig_orientation(data, main + [e for e in ["E1:post"] if e in data], videos, tols, boot, out)
    if do("shape"):
        fig_shape(data, main + [e for e in ["E1raw:poly"] if e in data], out)
    if a.config and do("examples"):
        fig_examples(data, a.config, a.split, out, main4)
    if a.config and do("reversals"):
        fig_reversals(data, a.config, a.split, out, main)                     # every compared method
    if a.config and do("random"):
        fig_random(data, a.config, a.split, out, main4, videos, tols, a.random_seed)


if __name__ == "__main__":
    main()
