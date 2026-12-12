"""
Summary of the K ablation (scripts/run_k_ablation.sh): the shaft metrics of every decoding route as a function
of K, the number of ordered points, mean ± SD over seeds (each metric pooled over the frames of a seed, as in
scripts/paper_seed_stats.py).

Routes: Ours (field decoding) = E1 poly_, Ours (field unused) = E1 post_ (the mask route), Ours w/o Field Head =
baseline post_ (the mask baseline).
The shape metrics (turning-angle error, wiggle, curvature) compare against the GT sampled with the same K, so the
GT's own wiggle at every K is listed as a reference (it is annotation noise; the ideal is 0).

    uv run python scripts/k_ablation_summary.py [--root outputs/k_ablation] [--split test]

Writes <root>/k_ablation.md, k_ablation.csv (per arm, seed, K) and fig_k_ablation.pdf/.png.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_polyline_val import metrics  # noqa: E402
from paper_figures import ENTRIES, INK, INK2, md_table, save, shaft_counts, style  # noqa: E402

ROUTES = [("E1", "poly_", "E1:poly", "Ours (field decoding)"),
          ("E1", "post_", "E1:post", "Ours (field unused)"),
          ("baseline", "post_", "baseline:post", "Ours w/o Field Head")]
METRICS = [("curve_f1@5", "Curve F1 @5 px", 1, 3), ("fp_len_px", "Off-shaft (px)", 1, 2),
           ("break_f1", "Break F1", 1, 3), ("order_flip_rate", "Flips (%)", 100, 2),
           ("curv_mae_per_kpx", "Curv. err (1/kpx)", 1, 1), ("turn_err_deg", "Turn err (deg)", 1, 1),
           ("wiggle_deg", "Wiggle (deg)", 1, 1)]


def msd(v, nd):
    v = np.asarray(v, float)
    return f"{v.mean():.{nd}f}" if len(v) == 1 else f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="outputs/k_ablation")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--tols", nargs=2, type=float, default=[5.0, 10.0])
    a = p.parse_args()
    root, tols = Path(a.root), a.tols

    rows, gt_w = [], {}
    for f in sorted(root.glob(f"*_s*/K*/{a.split}_sequences/per_frame.csv")):
        m = re.fullmatch(r"(.+)_s(\d+)", f.parents[2].name)
        k = int(f.parents[1].name[1:])
        arm, seed = m.group(1), int(m.group(2))
        df = pd.read_csv(f)
        videos = pd.Index(sorted(df.seq.unique()))
        for run, src, key, name in ROUTES:
            if run != arm or f"{src}valid" not in df:
                continue
            r = metrics(shaft_counts(df, src, videos, tols).sum(0), tols)
            rows.append({"route": key, "method": name, "seed": seed, "K": k, **{mk: r[mk] for mk, *_ in METRICS}})
        v = df.poly_valid == 1 if "poly_valid" in df else df.post_valid == 1
        col = "poly_wiggle_gt_deg" if "poly_wiggle_gt_deg" in df else "post_wiggle_gt_deg"
        gt_w.setdefault(k, []).append(df.loc[v, col].mean())
    if not rows:
        sys.exit(f"no results under {root}/*_s*/K*/{a.split}_sequences/per_frame.csv")
    res = pd.DataFrame(rows).sort_values(["route", "K", "seed"])
    res.to_csv(root / "k_ablation.csv", index=False)

    Ks = sorted(res.K.unique())
    md = [f"# K ablation ({a.split})\n",
          "Mean ± SD over seeds (metric pooled over the frames of a seed). K = number of ordered points; "
          "every other result uses K = 16. Shape metrics compare against the GT sampled with the same K.\n",
          "Seeds per route and K: " + "; ".join(
              f"{name} {sorted(res[res.route == key].seed.unique().tolist())}" for _, _, key, name in ROUTES
              if (res.route == key).any()) + "\n"]
    for mk, title, sc, nd in METRICS:
        t = []
        for _, _, key, name in ROUTES:
            sub = res[res.route == key]
            if sub.empty:
                continue
            t.append({"Method": name, **{f"K={k}": msd(sub[sub.K == k][mk] * sc, nd) if (sub.K == k).any() else "–"
                                         for k in Ks}})
        if mk == "wiggle_deg":
            t.append({"Method": "Ground truth (annotation noise)",
                      **{f"K={k}": f"{np.mean(gt_w[k]):.1f}" for k in Ks}})
        md += [f"## {title}\n", md_table(pd.DataFrame(t)), ""]
    (root / "k_ablation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # figure: Curve F1, off-shaft length, turning-angle error and wiggle against K (mean over seeds, bar = range over seeds)
    import matplotlib.pyplot as plt
    style()
    panels = [("curve_f1@5", "Curve F1 @5 px"), ("fp_len_px", "Off-shaft length (px)"),
              ("turn_err_deg", "Turning-angle error (°)"), ("wiggle_deg", "Wiggle (°)")]
    log_ticks = {"fp_len_px": [1, 2, 5, 10, 20], "wiggle_deg": [0.1, 0.3, 1, 3, 10, 30, 100]}
    fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 2.3))
    routes = [r for r in ROUTES if (res.route == r[2]).any()]
    dodge = {r[2]: 2 ** (0.07 * (j - (len(routes) - 1) / 2)) for j, r in enumerate(routes)}  # small x offset
    for ax, (mk, yl) in zip(axes, panels):
        if mk == "wiggle_deg":  # GT sampled with the same K: annotation noise grows with K too
            ax.plot(Ks, [np.mean(gt_w[k]) for k in Ks], "--", color=INK, lw=1.0, label="Ground truth", zorder=1)
        for _, _, key, name in routes:
            sub = res[res.route == key].groupby("K")[mk]
            mean, lo, hi = sub.mean(), sub.min(), sub.max()
            x = mean.index.to_numpy() * dodge[key]
            c = ENTRIES[key][3]
            ax.vlines(x, lo, hi, color=c, lw=1.4, alpha=0.6)
            ax.plot(x, mean.values, "-o", color=c, ms=3.4, lw=1.3, mec="white", mew=0.5, label=name)
        ax.set_xscale("log", base=2)
        # every K gets a tick; only powers of two get a label (the panels are too narrow for all of them)
        ax.set_xticks(Ks, [str(k) if k & (k - 1) == 0 else "" for k in Ks])
        ax.minorticks_off()
        ax.tick_params(axis="x", labelsize=6)
        ax.axvline(16, color=INK2, lw=0.8, ls=":", zorder=0)
        ax.set_xlabel("K (ordered points)")
        ax.set_ylabel(yl)
        ax.grid(axis="x", visible=False)
        if mk in log_ticks:
            ax.set_yscale("log")
            ax.set_yticks(log_ticks[mk], [f"{t:g}" for t in log_ticks[mk]])
            ax.minorticks_off()
    h, l = axes[-1].get_legend_handles_labels()
    order = [l.index(n) for _, _, _, n in routes] + [l.index("Ground truth")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=len(order), frameon=False,
               fontsize=7, handletextpad=0.4, columnspacing=1.4, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "dot: mean over seeds; bar: range over seeds; points offset slightly in K for "
             "legibility; dotted: K = 16 (all other results)", ha="center", fontsize=6, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9), w_pad=1.0)
    save(fig, root, "fig_k_ablation")
    print(f"wrote {root / 'k_ablation.md'}, {root / 'k_ablation.csv'}, {root / 'fig_k_ablation.pdf'}")


if __name__ == "__main__":
    main()
