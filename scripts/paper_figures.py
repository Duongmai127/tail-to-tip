"""
Results tables and figures for the paper (ordered visible shaft, docs/ordered_shaft/README.md).

Reads <root>/<run>_s<seed>/<split>_sequences/per_frame.csv of every entry (written by scripts/evaluate.py,
scripts/run_baseline_test.sh) and writes to --out:
  tables.md + table_*.csv   shaft metrics, differences to the reference with 95 % CIs, segmentation,
                            orientation by endpoint visibility, curve F1 by number of visible pieces
  fig1_forest       reference advantage over every other entry, per metric, with 95 % CIs
  fig2_per_video    curve F1@5 per test video
  fig3_pieces       curve F1@5 by number of visible shaft pieces
  fig4_orientation  tail->tip order flips along the test set, and flip rate by endpoint visibility
  fig5_shape        per-frame turn error and wiggle
  fig6_segmentation Dice, clDice, tail / tip F1 of the models with a mask
  fig7_examples     frames with GT and predictions (needs the frames: --config with the data paths)
(.pdf and .png). CIs: videos resampled with replacement, the same draw for every entry (paired); one seed.

    uv run python scripts/paper_figures.py --root outputs/polyline --split test --out outputs/paper \
        --config configs/local/polyline768.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_polyline_val import COUNTS, metrics, video_counts  # noqa: E402

# entry -> (run, column prefix, label, colour); colours = fixed categorical order, validated for CVD
ENTRIES = {
    "E1:poly": ("E1", "poly_", "Ours (field decoding)", "#257de0"),
    "baseline:post": ("baseline", "post_", "Mask + post-processing", "#f47230"),
    "nnunet:post": ("nnunet", "post_", "nnU-Net + post-processing", "#00b894"),
    "hrnet:poly": ("hrnet", "poly_", "HRNet keypoints", "#f2a600"),
    "transunet:post": ("transunet", "post_", "TransUNet + post-processing", "#6a4ce2"),
    "sam:post": ("sam", "post_", "SAM + post-processing", "#ec4647"),
    "midpose:poly": ("midpose", "poly_", "MID-POSE keypoints", "#ee7fac"),   # palette slot 5, shared with E2
                                                                              # (never drawn together)
    "E2:poly": ("E2", "poly_", "Ours + learned decoder", "#ee7fac"),
    "E1:post": ("E1", "post_", "Ours, mask route", "#008a17"),
}
MASK_RUNS = {"E1": "Ours", "baseline": "Mask + post-processing", "E2": "Ours + learned decoder",
             "nnunet": "nnU-Net", "transunet": "TransUNet", "sam": "SAM"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# metric -> (label, higher is better, scale for display)
SHAFT = {
    "curve_f1@5": ("Curve F1 @5 px", True, 1), "curve_f1@10": ("Curve F1 @10 px", True, 1),
    "curve_f1@5_multi": ("Curve F1 @5 px, 2+ pieces", True, 1), "chamfer_px": ("Chamfer (px)", False, 1),
    "fp_len_px": ("Off-shaft length (px)", False, 1), "break_f1": ("Break F1", True, 1),
    "order_flip_rate": ("Order flips (%)", False, 100), "reversals_per_100": ("Reversals / 100 pairs", False, 1),
    "curv_mae_per_kpx": ("Curvature error (1/kpx)", False, 1), "turn_err_deg": ("Turn error (deg)", False, 1),
    "wiggle_deg": ("Wiggle (deg)", False, 1), "end_type_acc": ("End-type accuracy", True, 1),
}
FOREST = ["curve_f1@5", "curve_f1@5_multi", "fp_len_px", "break_f1", "order_flip_rate", "curv_mae_per_kpx",
          "turn_err_deg", "wiggle_deg"]
SHORT = {"curve_f1@5_multi": "F1 @5, 2+ pieces", "fp_len_px": "Off-shaft length (px)"}
LOGX = {"fp_len_px", "curv_mae_per_kpx", "turn_err_deg", "wiggle_deg"}       # symlog: spread over 2 decades
SEG = {"dice": ("Dice", True), "cl_dice": ("clDice", True), "dice_tol": ("Dice (boundary tol.)", True),
       "tail_f1": ("Tail F1", True), "tip_f1": ("Tip F1", True)}
SEG_COUNTS = ["n", "dice", "cl", "cl_n", "tol", "tail_tp", "tail_fp", "tail_fn", "tip_tp", "tip_fp", "tip_fn"]


# ---- data -----------------------------------------------------------------------------------------------
def load(root: Path, split: str, seed: int, entries) -> dict[str, pd.DataFrame]:
    out = {}
    for e in entries:
        run = ENTRIES[e][0]
        f = root / f"{run}_s{seed}" / f"{split}_sequences" / "per_frame.csv"
        if f.exists():
            out[e] = pd.read_csv(f, dtype={"poly_breaks": str, "post_breaks": str}).sort_values(
                ["seq", "frame"]).reset_index(drop=True)
        else:
            print(f"skip {e}: no {f}")
    return out


def shaft_counts(df, src, videos, tols, rows=None) -> np.ndarray:
    d = df if rows is None else df[rows]
    return video_counts(d, tols, src).reindex(videos).fillna(0).to_numpy(float)


def seg_counts(df, videos) -> np.ndarray:
    d = pd.DataFrame({"seq": df.seq, "n": 1, "dice": df.mask_dice, "cl": df.mask_cl_dice.fillna(0),
                      "cl_n": df.mask_cl_dice.notna().astype(int), "tol": df.mask_dice_tol,
                      **{f"{k}_{x}": df[f"{k}_{x}"] for k in ("tail", "tip") for x in ("tp", "fp", "fn")}})
    return d.groupby("seq")[SEG_COUNTS].sum().reindex(videos).fillna(0).to_numpy(float)


def seg_metrics(c) -> dict:
    g = lambda k: c[..., SEG_COUNTS.index(k)]
    f1 = lambda k: 2 * g(f"{k}_tp") / (2 * g(f"{k}_tp") + g(f"{k}_fp") + g(f"{k}_fn"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"dice": g("dice") / g("n"), "cl_dice": g("cl") / g("cl_n"), "dice_tol": g("tol") / g("n"),
                "tail_f1": f1("tail"), "tip_f1": f1("tip")}


class Boot:
    """Video bootstrap shared by all entries (paired)."""

    def __init__(self, n_videos: int, n_boot: int, seed: int = 0):
        self.idx = np.random.default_rng(seed).integers(0, n_videos, (n_boot, n_videos))

    def __call__(self, counts: np.ndarray, fn) -> dict:
        return fn(counts[self.idx].sum(1))                      # [B, C] -> metric arrays [B]


def ci(a) -> tuple[float, float]:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return tuple(np.percentile(a, [2.5, 97.5])) if len(a) else (np.nan, np.nan)


# ---- tables ---------------------------------------------------------------------------------------------
def fmt(v, k, scale=1):
    if not np.isfinite(v):
        return "–"
    v = v * scale
    return f"{v:.3f}" if abs(v) < 2 and "px" not in k and "deg" not in k else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


# ---- plotting -------------------------------------------------------------------------------------------
def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "DejaVu Sans"})


def save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"wrote {out / name}.pdf/.png")


def short(seq: str) -> str:
    return seq.split("/")[-1].replace("2026-02-24_", "stent_")


def fig_forest(diffs: pd.DataFrame, ref: str, others, out):
    import matplotlib.pyplot as plt
    ncol = 4
    nrow = int(np.ceil(len(FOREST) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.35 * nrow * (0.5 + 0.22 * len(others))), sharey=True)
    for ax, k in zip(axes.flat, FOREST):
        label, hi, scale = SHAFT[k]
        sign = 1 if hi else -1                                   # plotted: advantage of ref (> 0 = ref better)
        for i, e in enumerate(others):
            r = diffs[(diffs.B == e) & (diffs.metric == k)]
            if r.empty:
                continue
            d, lo, up = (-sign * scale * r[c].iloc[0] for c in ("delta", "ci_lo", "ci_hi"))
            lo, up = min(lo, up), max(lo, up)
            sig = lo > 0 or up < 0
            ax.plot([lo, up], [i, i], color=ENTRIES[e][3], lw=2, solid_capstyle="round")
            ax.plot(d, i, "o", ms=6, mfc=ENTRIES[e][3] if sig else "white", mec=ENTRIES[e][3], mew=1.5)
        ax.axvline(0, color=INK2, lw=0.8)
        if k in LOGX:
            ax.set_xscale("symlog", linthresh=1)
            lo_, hi_ = ax.get_xlim()
            t = [v for v in (-10, -1, 0, 1, 10, 100) if lo_ <= v <= hi_]
            ax.set_xticks(t, [f"{v:g}" for v in t])
            ax.minorticks_off()
        ax.set_title(SHORT.get(k, label), loc="left")
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.15)
    for ax in axes.flat[len(FOREST):]:
        ax.axis("off")
    axes[0, 0].set_yticks(range(len(others)), [ENTRIES[e][2] for e in others])
    axes[0, 0].invert_yaxis()
    fig.supxlabel(f"Advantage of {ENTRIES[ref][2]} (> 0: ours better; filled: 95 % CI excludes 0)",
                  fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig1_forest")


def fig_per_video(per_video: pd.DataFrame, entries, out):
    import matplotlib.pyplot as plt
    pv = per_video.sort_values(entries[0])
    fig, ax = plt.subplots(figsize=(3.6, 0.28 * len(pv) + 0.9))
    y = np.arange(len(pv))
    for z, e in enumerate(entries):                             # first entry (ours) drawn last, on top
        ax.plot(pv[e], y, "o", ms=6.5 if z == 0 else 5.5, mfc=ENTRIES[e][3], mec="white", mew=1,
                label=ENTRIES[e][2], zorder=10 - z)
    ax.set_yticks(y, [f"{short(s)} ({n})" for s, n in zip(pv.index, pv.n)])
    ax.set_xlabel("Curve F1 @5 px")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handletextpad=0.2)
    save(fig, out, "fig2_per_video")


def fig_pieces(tab: pd.DataFrame, entries, out):
    import matplotlib.pyplot as plt
    groups = list(dict.fromkeys(tab.group))
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    w = 0.7 / len(entries)
    for i, e in enumerate(entries):
        t = tab[tab.entry == e].set_index("group").reindex(groups)
        x = np.arange(len(groups)) + (i - (len(entries) - 1) / 2) * w
        ax.errorbar(x, t.value, yerr=[t.value - t.lo, t.hi - t.value], fmt="o", ms=5, color=ENTRIES[e][3],
                    mec="white", mew=0.8, elinewidth=1.5, capsize=0, label=ENTRIES[e][2])
    n = tab.drop_duplicates("group").set_index("group").n.reindex(groups)
    ax.set_xticks(range(len(groups)), [f"{g}\n(n={int(k)})" for g, k in zip(groups, n)])
    ax.set_xlabel("Visible shaft pieces (GT)")
    ax.set_ylabel("Curve F1 @5 px")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2, handletextpad=0.2)
    save(fig, out, "fig3_pieces")


def fig_orientation(data, entries, vis_tab: pd.DataFrame, out):
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 0.35 * len(entries) + 1.2), gridspec_kw={"width_ratios": [3, 1.1]})
    ref = data[entries[0]]
    seqs = list(dict.fromkeys(ref.seq))
    starts = ref.groupby("seq", sort=False).cumcount().eq(0)
    x_of = {(q, f): i for i, (q, f) in enumerate(zip(ref.seq, ref.frame))}
    one = (ref.tail_visible.astype(int) + ref.tip_visible.astype(int)) == 1
    for i in np.flatnonzero(one.to_numpy()):                     # one endpoint hidden: shaded background
        a.axvspan(i - 0.5, i + 0.5, color="#efefef", lw=0, zorder=0)
    for r, e in enumerate(entries):
        df = data[e]
        src = ENTRIES[e][1]
        fl = df[df[f"{src}order_flip"] == 1]
        xs = [x_of[(q, f)] for q, f in zip(fl.seq, fl.frame)]
        a.vlines(xs, r - 0.35, r + 0.35, color=ENTRIES[e][3], lw=1.6)
        a.text(len(ref) + 8, r, f"{len(xs)}", va="center", fontsize=7.5, color=INK)
    for i in np.flatnonzero(starts.to_numpy())[1:]:
        a.axvline(i - 0.5, color=AXIS, lw=0.6)
    mids = [np.mean(np.flatnonzero((ref.seq == q).to_numpy())) for q in seqs]
    a.set_xticks(mids, [short(q) for q in seqs], rotation=90, fontsize=6.5)
    a.set_yticks(range(len(entries)), [ENTRIES[e][2] for e in entries])
    a.set_ylim(len(entries) - 0.5, -0.5)
    a.set_xlim(-0.5, len(ref) + 30)
    a.grid(False)
    a.tick_params(axis="y", length=0)
    a.set_title("Frames with a reversed tail-to-tip order (grey: one endpoint hidden); count at right", loc="left")
    for r, e in enumerate(entries):
        t = vis_tab[vis_tab.entry == e].set_index("group")
        for j, (g, mk) in enumerate((("both endpoints visible", "o"), ("one endpoint hidden", "s"))):
            if g in t.index:
                v, lo, hi = (100 * t.loc[g, c] for c in ("value", "lo", "hi"))
                yy = r + (j - 0.5) * 0.3
                b.plot([lo, hi], [yy, yy], color=ENTRIES[e][3], lw=1.5)
                b.plot(v, yy, mk, ms=5, mfc=ENTRIES[e][3] if j else "white", mec=ENTRIES[e][3], mew=1.3)
    b.set_ylim(len(entries) - 0.5, -0.5)
    b.set_yticks([])
    b.set_xlabel("Order flips (%)")
    b.plot([], [], "o", mfc="white", mec=INK2, label="both visible")
    b.plot([], [], "s", mfc=INK2, mec=INK2, label="one hidden")
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out, "fig4_orientation")


def fig_shape(data, entries, wiggle_gt, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.33 * len(entries) + 0.9), sharey=True)
    for ax, (k, lab) in zip(axes, (("turn_err_deg", "Turn error per frame (deg)"), ("wiggle_deg", "Wiggle per frame (deg)"))):
        vals = [data[e].loc[data[e][f"{ENTRIES[e][1]}valid"] == 1, f"{ENTRIES[e][1]}{k}"].dropna() for e in entries]
        bp = ax.boxplot(vals, vert=False, whis=(5, 95), showfliers=False, widths=0.55, patch_artist=True,
                        medianprops=dict(color=INK, lw=1.5))
        for patch, e in zip(bp["boxes"], entries):
            patch.set(facecolor=ENTRIES[e][3], edgecolor="white", alpha=0.85)
        for w in bp["whiskers"] + bp["caps"]:
            w.set(color=INK2, lw=1)
        if k == "wiggle_deg":
            ax.axvline(wiggle_gt, color=INK, lw=1, ls="--")
            ax.text(wiggle_gt, len(entries) + 0.45, " GT mean", fontsize=7, color=INK, va="top")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(left=0)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(1, len(entries) + 1), [ENTRIES[e][2] for e in entries])
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, out, "fig5_shape")


def fig_segmentation(seg_tab: pd.DataFrame, runs, out):
    import matplotlib.pyplot as plt
    keys = ["dice", "cl_dice", "tail_f1", "tip_f1"]
    col = {r: ENTRIES[{"E1": "E1:poly", "baseline": "baseline:post", "nnunet": "nnunet:post", "E2": "E2:poly"}[r]][3]
           for r in runs}
    fig, axes = plt.subplots(1, len(keys), figsize=(7.2, 0.3 * len(runs) + 0.9), sharey=True)
    for ax, k in zip(axes, keys):
        t = seg_tab[seg_tab.metric == k].set_index("run").reindex(runs)
        for i, r in enumerate(runs):
            ax.plot([t.lo[r], t.hi[r]], [i, i], color=col[r], lw=2, solid_capstyle="round")
            ax.plot(t.value[r], i, "o", ms=6, mfc=col[r], mec="white", mew=1)
        ax.set_title(SEG[k][0], loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.2)
    axes[0].set_yticks(range(len(runs)), [MASK_RUNS[r] for r in runs])
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, out, "fig6_segmentation")


def parse_pts(s: str) -> np.ndarray:
    return np.array([[float(v) for v in p.split(",")] for p in str(s).split(";")])


def draw_shaft(ax, P, brk, color, lw=2.0):
    import matplotlib.patheffects as pe
    halo = [pe.Stroke(linewidth=lw + 2, foreground="white"), pe.Normal()]
    cut = np.flatnonzero(np.asarray(brk, bool)) + 1
    for piece in np.split(np.arange(len(P)), cut):
        ax.plot(P[piece, 0], P[piece, 1], "-", color=color, lw=lw, path_effects=halo, solid_capstyle="round")
    ax.plot(*P[0], "o", ms=6, mfc="white", mec=color, mew=1.8, path_effects=halo)     # tail side
    ax.plot(*P[-1], "^", ms=7, mfc=color, mec="white", mew=0.8)                        # tip side


def pick_examples(data, n_orient=2):
    """Rule-based picks (stated in the caption): orientation with one endpoint hidden, the widest gap to
    nnU-Net with 2+ pieces, the worst HRNet frame, and our worst frame."""
    e1, base = data["E1:poly"], data["baseline:post"]
    picks = []
    one = (e1.tail_visible.astype(int) + e1.tip_visible.astype(int)) == 1
    m = one & (base.post_order_flip == 1) & (e1.poly_order_flip == 0)
    cand = base[m].sort_values("post_curve_f1@5", ascending=False)
    for q in cand.seq.unique()[:n_orient]:
        i = cand[cand.seq == q].index[0]
        picks.append((i, "Baseline order reversed\n(one endpoint hidden)"))
    if "nnunet:post" in data:
        gap = e1["poly_curve_f1@5"] - data["nnunet:post"]["post_curve_f1@5"]
        gap[(e1.poly_n_pieces_gt < 2) | e1.index.isin([p[0] for p in picks])] = -np.inf
        picks.append((int(gap.idxmax()), "Occluded shaft\n(largest gap to nnU-Net)"))
    if "hrnet:poly" in data:
        picks.append((int(data["hrnet:poly"].poly_fp_len_px.idxmax()), "HRNet worst\n(off-shaft length)"))
    picks.append((int(e1["poly_curve_f1@5"].idxmin()), "Ours worst\n(curve F1)"))
    return picks


def fig_examples(data, cfg_path, split, out, cols):
    import matplotlib.pyplot as plt

    from curved_needle_tracking.config import Config
    from curved_needle_tracking.dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataset
    cfg = Config.load(cfg_path, [])
    ds = build_dataset(cfg, split, augment=False, poly_targets=True)
    e1 = data["E1:poly"]
    picks = pick_examples(data)
    fig, axes = plt.subplots(len(picks), len(cols) + 1, figsize=(1.45 * (len(cols) + 1), 1.5 * len(picks)))
    for r, (i, why) in enumerate(picks):
        item = ds[int(e1.idx[i])]
        img = np.asarray(item["image"], np.float32).transpose(1, 2, 0) * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
        G, gb = np.asarray(item["poly_points"]), np.asarray(item["poly_breaks"]) > 0.5
        ann = ds.data[int(e1.idx[i])]
        assert (ann["video_name"], int(ann["frame_id"])) == (e1.seq[i], int(e1.frame[i])), "dataset order differs"
        preds = {e: (parse_pts(data[e].loc[i, f"{ENTRIES[e][1]}pts"]),
                     np.array([c == "1" for c in str(data[e].loc[i, f"{ENTRIES[e][1]}breaks"]).zfill(len(G) - 1)]))
                 for e in cols}
        degenerate = lambda P: np.ptp(P, 0).max() < 1e-6        # nothing decoded: evaluation put one point at the centre
        allp = np.vstack([G] + ([] if degenerate(preds["E1:poly"][0]) else [preds["E1:poly"][0]]))
        c, half = allp.mean(0), max(70, 0.6 * np.ptp(allp, 0).max() + 25)
        for j, ax in enumerate(axes[r]):
            ax.imshow(np.clip(img, 0, 1))
            if j == 0:
                draw_shaft(ax, G, gb, "#ffffff", lw=2.2)
                ax.set_ylabel(why, fontsize=6.5, color=INK, rotation=0, ha="right", va="center", labelpad=4)
            else:
                e = cols[j - 1]
                if degenerate(preds[e][0]):
                    ax.text(0.5, 0.5, "no shaft\ndetected", transform=ax.transAxes, ha="center", va="center",
                            fontsize=7, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85))
                else:
                    draw_shaft(ax, *preds[e], ENTRIES[e][3])
                f1 = data[e].loc[i, f"{ENTRIES[e][1]}curve_f1@5"]
                flip = data[e].loc[i, f"{ENTRIES[e][1]}order_flip"] == 1
                ax.text(0.03, 0.03, f"F1 {f1:.2f}" + ("  reversed" if flip else ""), transform=ax.transAxes,
                        fontsize=6, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
            ax.set_xlim(c[0] - half, c[0] + half)
            ax.set_ylim(c[1] + half, c[1] - half)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title("Ground truth" if j == 0 else ENTRIES[cols[j - 1]][2].replace(" + ", " +\n")
                             .replace(" (", "\n("), fontsize=6.5)
    fig.text(0.5, -0.01, "circle: tail-side end, triangle: tip-side end; gaps: predicted breaks",
             ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout(w_pad=0.3, h_pad=0.3)
    save(fig, out, "fig7_examples")


# ---- main -----------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="outputs/polyline")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--seed", type=int, default=29)
    p.add_argument("--out", default="outputs/paper")
    p.add_argument("--entries", nargs="*", default=list(ENTRIES), help=f"subset of {list(ENTRIES)}; first = reference")
    p.add_argument("--boot", type=int, default=5000)
    p.add_argument("--tols", nargs=2, type=float, default=[5.0, 10.0])
    p.add_argument("--config", default=None, help="config with the data paths, for fig7 (frames); omit to skip it")
    a = p.parse_args()
    root, out, tols = Path(a.root), Path(a.out), a.tols
    out.mkdir(parents=True, exist_ok=True)
    style()

    data = load(root, a.split, a.seed, a.entries)
    entries = [e for e in a.entries if e in data]
    ref = entries[0]
    videos = pd.Index(sorted(data[ref].seq.unique()))
    for e in entries:                                            # every entry scored on the same frames
        assert (data[e][["seq", "frame"]].to_numpy() == data[ref][["seq", "frame"]].to_numpy()).all(), e
    boot = Boot(len(videos), a.boot)
    md = [f"# Results tables ({a.split}, seed {a.seed}, {len(data[ref])} frames, {len(videos)} videos)\n",
          "95 % CIs: test videos resampled with replacement (paired across methods), "
          f"{a.boot} draws. Pixels of the 768-px input.\n"]

    # 1. shaft metrics + differences to the reference
    C = {e: shaft_counts(data[e], ENTRIES[e][1], videos, tols) for e in entries}
    point = {e: metrics(C[e].sum(0), tols) for e in entries}
    B = {e: boot(C[e], lambda c: metrics(c, tols)) for e in entries}
    keys = [k for k in SHAFT if k in point[ref]]
    t1 = pd.DataFrame([{"Method": ENTRIES[e][2], **{SHAFT[k][0]: fmt(point[e][k], k, SHAFT[k][2]) for k in keys}}
                       for e in entries])
    gt_w = float(np.mean([data[ref].loc[data[ref].poly_valid == 1, "poly_wiggle_gt_deg"].mean()]))
    md += ["## Table 1. Ordered visible shaft\n", md_table(t1),
           f"\nGround-truth wiggle: {gt_w:.2f} deg. End-type accuracy: only methods that output end types.\n"]
    t1.to_csv(out / "table1_shaft.csv", index=False)
    rows = []
    for e in entries[1:]:
        for k in keys:
            dv = B[e][k] - B[ref][k]
            lo, hi = ci(dv)
            rows.append({"A": ref, "B": e, "metric": k, "delta": point[e][k] - point[ref][k], "ci_lo": lo, "ci_hi": hi})
    diffs = pd.DataFrame(rows)
    diffs.to_csv(out / "table2_differences.csv", index=False)
    t2 = []
    for e in entries[1:]:
        r = {"Method": ENTRIES[e][2]}
        for k in FOREST:
            d = diffs[(diffs.B == e) & (diffs.metric == k)].iloc[0]
            s = SHAFT[k][2]
            star = "*" if d.ci_lo > 0 or d.ci_hi < 0 else ""
            r[SHAFT[k][0]] = f"{d.delta * s:+.3g} [{d.ci_lo * s:+.3g}, {d.ci_hi * s:+.3g}]{star}"
        t2.append(r)
    md += [f"## Table 2. Difference to {ENTRIES[ref][2]} (method − ours; * = 95 % CI excludes 0)\n",
           md_table(pd.DataFrame(t2)), ""]

    # 2. segmentation (methods with a mask)
    runs = [r for r in MASK_RUNS if any(ENTRIES[e][0] == r for e in entries)]
    runs = [r for r in runs if r != "hrnet"]
    mask_df = {r: data[next(e for e in entries if ENTRIES[e][0] == r)] for r in runs}
    S = {r: seg_counts(mask_df[r], videos) for r in runs}
    SB = {r: boot(S[r], seg_metrics) for r in runs}
    seg_rows, t3 = [], []
    ref_run = ENTRIES[ref][0]
    for r in runs:
        pt = seg_metrics(S[r].sum(0))
        row = {"Method": MASK_RUNS[r]}
        for k in SEG:
            lo, hi = ci(SB[r][k])
            seg_rows.append({"run": r, "metric": k, "value": pt[k], "lo": lo, "hi": hi})
            cell = f"{pt[k]:.3f}"
            if r != ref_run and ref_run in S:
                dlo, dhi = ci(SB[r][k] - SB[ref_run][k])
                cell += f" ({pt[k] - seg_metrics(S[ref_run].sum(0))[k]:+.3f}{'*' if dlo > 0 or dhi < 0 else ''})"
            row[SEG[k][0]] = cell
        for k in ("tail", "tip"):
            e = mask_df[r][f"{k}_loc_err_px"].dropna()
            row[f"{k.title()} error, median (px)"] = f"{e.median():.2f}" if len(e) else "–"
        t3.append(row)
    seg_tab = pd.DataFrame(seg_rows)
    seg_tab.to_csv(out / "table3_segmentation_ci.csv", index=False)
    md += ["## Table 3. Segmentation and endpoints (methods with a mask; in brackets: difference to ours, "
           "* = 95 % CI excludes 0)\n", md_table(pd.DataFrame(t3)), ""]

    # 3. orientation by endpoint visibility, curve F1 by pieces
    nvis = data[ref].tail_visible.astype(int) + data[ref].tip_visible.astype(int)
    pieces = data[ref].poly_n_pieces_gt.clip(upper=3)
    groups = {"vis": [("both endpoints visible", nvis == 2), ("one endpoint hidden", nvis == 1)],
              "pieces": [(str(k) if k < 3 else "3+", pieces == k) for k in (1, 2, 3)]}
    vis_rows, pc_rows = [], []
    for e in entries:
        for (g, m), store, k in [(x, vis_rows, "order_flip_rate") for x in groups["vis"]] + \
                                [(x, pc_rows, "curve_f1@5") for x in groups["pieces"]]:
            c = shaft_counts(data[e], ENTRIES[e][1], videos, tols, rows=m.to_numpy())
            v = metrics(c.sum(0), tols)[k]
            lo, hi = ci(boot(c, lambda q: metrics(q, tols))[k])
            store.append({"entry": e, "group": g, "n": int(m.sum()), "value": v, "lo": lo, "hi": hi,
                          "events": int(round(v * c.sum(0)[COUNTS.index("n_oriented")])) if k == "order_flip_rate" else None})
    vis_tab, pc_tab = pd.DataFrame(vis_rows), pd.DataFrame(pc_rows)
    vis_tab.to_csv(out / "table4_orientation_by_visibility.csv", index=False)
    pc_tab.to_csv(out / "table5_f1_by_pieces.csv", index=False)
    t4 = vis_tab.pivot(index="entry", columns="group", values="events").reindex(entries)
    t4 = pd.DataFrame({"Method": [ENTRIES[e][2] for e in entries],
                       **{f"{g} (n={int(vis_tab[vis_tab.group == g].n.iloc[0])})":
                          [f"{int(t4.loc[e, g])} ({100 * vis_tab[(vis_tab.entry == e) & (vis_tab.group == g)].value.iloc[0]:.1f} %)"
                           for e in entries] for g, _ in groups["vis"]}})
    md += ["## Table 4. Frames with a reversed tail-to-tip order, by endpoint visibility (GT)\n", md_table(t4), ""]
    t5 = pc_tab.pivot(index="entry", columns="group", values="value").reindex(entries)
    t5 = pd.DataFrame({"Method": [ENTRIES[e][2] for e in entries],
                       **{f"{g} piece(s) (n={int(pc_tab[pc_tab.group == g].n.iloc[0])})":
                          [f"{t5.loc[e, g]:.3f}" for e in entries] for g in t5.columns}})
    md += ["## Table 5. Curve F1 @5 px by number of visible shaft pieces (GT)\n", md_table(t5), ""]

    # per-video curve F1
    pv = pd.DataFrame({e: video_counts(data[e], tols, ENTRIES[e][1]).reindex(videos).pipe(
        lambda d: d["f1a"] / d["n"]) for e in entries})
    pv["n"] = data[ref].groupby("seq").size().reindex(videos)
    pv.to_csv(out / "table6_per_video_f1.csv")
    (out / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {out / 'tables.md'}")

    # figures
    main4 = [e for e in ("E1:poly", "baseline:post", "nnunet:post", "hrnet:poly") if e in entries]
    fig_forest(diffs, ref, entries[1:], out)
    fig_per_video(pv, main4, out)
    fig_pieces(pc_tab, main4, out)
    fig_orientation(data, [e for e in entries if e != "E1:post"], vis_tab, out)
    fig_shape(data, entries, gt_w, out)
    fig_segmentation(seg_tab, runs, out)
    if a.config:
        fig_examples(data, a.config, a.split, out, main4)


if __name__ == "__main__":
    main()
