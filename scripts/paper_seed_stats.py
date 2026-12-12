"""
Multi-seed results tables for the paper (companion of scripts/paper_figures.py, which is single-seed).

For every entry of paper_figures.ENTRIES, reads <root>/<run>_s<seed>/<split>_sequences/per_frame.csv for each
seed in --seeds that exists. Each metric is computed per seed (pooled over frames), then reported as the mean
and SD over seeds. A method with one seed is reported as that value (n = 1).

Differences to the reference (first entry) use a two-level bootstrap. Each draw resamples the test videos with
replacement (the same draw for every entry: paired), then resamples each run's seeds with replacement and
averages the metric over them. Entries of the same run (E1:poly, E1:post) share the seed draw. A difference
whose 95 % CI excludes 0 is marked *. Single-seed entries contribute no seed variance.

    uv run python scripts/paper_seed_stats.py --split test --out outputs/paper/seeds
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_polyline_val import COUNTS, metrics  # noqa: E402
from paper_figures import ENTRIES, MASK_RUNS, SEG, SHAFT, ci, md_table, seg_counts, seg_metrics, \
    shaft_counts  # noqa: E402

ENTRIES = {**ENTRIES, "E1raw:poly": ("E1raw", "poly_", "Ours, no skeleton smoothing", "#888888")}
MAIN = ["curve_f1@5", "curve_f1@5_multi", "fp_len_px", "break_f1", "order_flip_rate", "curv_mae_per_kpx",
        "turn_err_deg", "wiggle_deg"]


def load(root: Path, split: str, seeds, entries) -> dict[str, dict[int, pd.DataFrame]]:
    out = {}
    for e in entries:
        run = ENTRIES[e][0]
        got = {}
        for s in seeds:
            f = root / f"{run}_s{s}" / f"{split}_sequences" / "per_frame.csv"
            if f.exists():
                got[s] = pd.read_csv(f, dtype={"poly_breaks": str, "post_breaks": str}).sort_values(
                    ["seq", "frame"]).reset_index(drop=True)
        if got:
            out[e] = got
            print(f"{e}: seeds {sorted(got)}")
        else:
            print(f"skip {e}: no seeds")
    return out


class HBoot:
    """Two-level bootstrap: videos (paired across entries), then seeds within each run."""

    def __init__(self, n_videos, n_boot, seed=0):
        self.rng = np.random.default_rng(seed)
        self.vid = self.rng.integers(0, n_videos, (n_boot, n_videos))
        self.n_boot = n_boot
        self.seed_draw = {}

    def seeds(self, run, n_seeds):
        if run not in self.seed_draw:
            self.seed_draw[run] = self.rng.integers(0, n_seeds, (self.n_boot, n_seeds))
        return self.seed_draw[run]

    def __call__(self, run, counts: np.ndarray, fn) -> dict:
        """counts [S, V, C] -> {metric: [B]} (mean over resampled seeds)."""
        S = counts.shape[0]
        per = fn(counts[:, self.vid].sum(2))                      # {k: [S, B]}
        sd = self.seeds(run, S)                                    # [B, S]
        b = np.arange(self.n_boot)[:, None]
        with warnings.catch_warnings():                # all-NaN draws (metric undefined, e.g. no end types)
            warnings.simplefilter("ignore", RuntimeWarning)
            return {k: np.nanmean(v.T[b, sd], axis=1) if np.ndim(v) == 2 else v for k, v in per.items()}


def msd(vals, scale=1, nd=3):
    v = np.asarray(vals, float) * scale
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}"


def nd_of(k):
    return 3 if SHAFT.get(k, ("", True, 1))[2] == 1 and ("f1" in k or "acc" in k) else 2 if k in (
        "fp_len_px", "order_flip_rate") else 1


def episodes(df, src):
    """Runs of adjacent annotated frames (frames are subsampled, so numbers skip) with a reversed order."""
    n = 0
    for _, g in df.groupby("seq"):
        fl = (g[f"{src}order_flip"] == 1).to_numpy()
        n += int((fl & ~np.r_[False, fl[:-1]]).sum())
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="outputs/polyline")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--seeds", nargs="+", type=int, default=[29, 42, 127])
    p.add_argument("--out", default="outputs/paper/seeds")
    p.add_argument("--entries", nargs="*", default=list(ENTRIES), help="first = reference")
    p.add_argument("--boot", type=int, default=5000)
    p.add_argument("--tols", nargs=2, type=float, default=[5.0, 10.0])
    a = p.parse_args()
    root, out, tols = Path(a.root), Path(a.out), a.tols
    out.mkdir(parents=True, exist_ok=True)

    data = load(root, a.split, a.seeds, a.entries)
    entries = [e for e in a.entries if e in data]
    ref = entries[0]
    ref_df = next(iter(data[ref].values()))
    videos = pd.Index(sorted(ref_df.seq.unique()))
    for e in entries:
        for s, df in data[e].items():
            assert (df[["seq", "frame"]].to_numpy() == ref_df[["seq", "frame"]].to_numpy()).all(), (e, s)
    boot = HBoot(len(videos), a.boot)
    seeds_of = {e: sorted(data[e]) for e in entries}
    md = [f"# Multi-seed results ({a.split}, {len(ref_df)} frames, {len(videos)} videos)\n",
          "Mean ± SD over seeds (metric pooled over frames per seed); a single value = one seed. "
          f"* = 95 % CI of the difference to {ENTRIES[ref][2]} excludes 0 (two-level bootstrap: videos paired "
          f"across methods, seeds resampled within each run; {a.boot} draws). Pixels of the 768-px input.\n",
          "Seeds: " + "; ".join(f"{ENTRIES[e][2]} {seeds_of[e]}" for e in entries) + "\n"]

    # ---- 1. shaft metrics ----
    C = {e: np.stack([shaft_counts(data[e][s], ENTRIES[e][1], videos, tols) for s in seeds_of[e]]) for e in entries}
    per_seed = {e: [metrics(c.sum(0), tols) for c in C[e]] for e in entries}
    B = {e: boot(ENTRIES[e][0], C[e], lambda c: metrics(c, tols)) for e in entries}
    rows, diffs = [], []
    for e in entries:
        r = {"Method": ENTRIES[e][2], "Seeds": len(seeds_of[e])}
        for k in MAIN:
            _, hi, sc = SHAFT[k]
            vals = [m[k] for m in per_seed[e]]
            cell = msd(vals, sc, nd_of(k))
            if e != ref:
                d = B[e][k] - B[ref][k]
                lo, up = ci(d)
                delta = np.mean(vals) - np.mean([m[k] for m in per_seed[ref]])
                diffs.append({"entry": e, "metric": k, "delta": delta * sc, "ci_lo": lo * sc, "ci_hi": up * sc})
                if lo > 0 or up < 0:
                    cell += " *"
            r[SHAFT[k][0]] = cell
        rows.append(r)
    pd.DataFrame([{"entry": e, "seed": s, **m} for e in entries for s, m in zip(seeds_of[e], per_seed[e])]
                 ).to_csv(out / "per_seed_shaft.csv", index=False)
    gt_w = ref_df.loc[ref_df.poly_valid == 1, "poly_wiggle_gt_deg"].mean()
    md += ["## Table 1. Ordered visible shaft\n", md_table(pd.DataFrame(rows)),
           f"\nGround-truth wiggle: {gt_w:.2f} deg.\n"]
    dd = pd.DataFrame(diffs)
    dd.to_csv(out / "differences.csv", index=False)
    t2 = []
    for e in entries[1:]:
        r = {"Method": ENTRIES[e][2]}
        for k in MAIN:
            x = dd[(dd.entry == e) & (dd.metric == k)].iloc[0]
            star = " *" if x.ci_lo > 0 or x.ci_hi < 0 else ""
            r[SHAFT[k][0]] = f"{x.delta:+.3g} [{x.ci_lo:+.3g}, {x.ci_hi:+.3g}]{star}"
        t2.append(r)
    md += [f"## Table 2. Difference to {ENTRIES[ref][2]} (method − ours, mean over seeds, 95 % CI)\n",
           md_table(pd.DataFrame(t2)), ""]

    # ---- 2. orientation by endpoint visibility + episodes ----
    nvis = ref_df.tail_visible.astype(int) + ref_df.tip_visible.astype(int)
    vis = [("Both ends visible", (nvis == 2).to_numpy()), ("One end hidden", (nvis == 1).to_numpy())]
    t3 = []
    for e in entries:
        src = ENTRIES[e][1]
        r = {"Method": ENTRIES[e][2]}
        for g, m in vis:
            cnt = [int((data[e][s].loc[m, f"{src}order_flip"] == 1).sum()) for s in seeds_of[e]]
            nor = [int(data[e][s].loc[m, f"{src}order_flip"].notna().sum()) for s in seeds_of[e]]
            pct = [100 * c / n for c, n in zip(cnt, nor)]
            cell = " / ".join(map(str, cnt)) + f" ({msd(pct, 1, 1)} %)"
            if e != ref:
                Ce = np.stack([shaft_counts(data[e][s], src, videos, tols, rows=m) for s in seeds_of[e]])
                Cr = np.stack([shaft_counts(data[ref][s], ENTRIES[ref][1], videos, tols, rows=m)
                               for s in seeds_of[ref]])
                fn = lambda c: metrics(c, tols)
                lo, up = ci(boot(ENTRIES[e][0], Ce, fn)["order_flip_rate"]
                            - boot(ENTRIES[ref][0], Cr, fn)["order_flip_rate"])
                if lo > 0 or up < 0:
                    cell += " *"
            r[f"{g} (n={int(m.sum())})"] = cell
        r["Flip episodes"] = " / ".join(str(episodes(data[e][s], src)) for s in seeds_of[e])
        r["Reversed frames, total"] = " / ".join(str(int((data[e][s][f"{src}order_flip"] == 1).sum()))
                                                 for s in seeds_of[e])
        t3.append(r)
    md += ["## Table 3. Frames with a reversed tail-to-tip order (per seed: counts separated by /)\n",
           md_table(pd.DataFrame(t3)), ""]

    # ---- 3. segmentation ----
    runs = [r for r in MASK_RUNS if any(ENTRIES[e][0] == r for e in entries)]
    mdf = {r: data[next(e for e in entries if ENTRIES[e][0] == r)] for r in runs}
    S = {r: np.stack([seg_counts(mdf[r][s], videos) for s in sorted(mdf[r])]) for r in runs}
    SB = {r: boot(r, S[r], seg_metrics) for r in runs}
    ref_run = ENTRIES[ref][0]
    t4 = []
    for r in runs:
        ps = [seg_metrics(c.sum(0)) for c in S[r]]
        row = {"Method": MASK_RUNS[r], "Seeds": len(ps)}
        for k in SEG:
            cell = msd([m[k] for m in ps])
            if r != ref_run:
                lo, up = ci(SB[r][k] - SB[ref_run][k])
                if lo > 0 or up < 0:
                    cell += " *"
            row[SEG[k][0]] = cell
        for k in ("tail", "tip"):
            row[f"{k.title()} error, median (px)"] = msd([mdf[r][s][f"{k}_loc_err_px"].median() for s in sorted(mdf[r])],
                                                         1, 2)
        t4.append(row)
    md += ["## Table 4. Segmentation and endpoints\n", md_table(pd.DataFrame(t4)), ""]

    # ---- 4. curve F1 by pieces ----
    pieces = ref_df.poly_n_pieces_gt.clip(upper=3)
    t5 = []
    for e in entries:
        r = {"Method": ENTRIES[e][2]}
        for k in (1, 2, 3):
            m = (pieces == k).to_numpy()
            vals = [metrics(shaft_counts(data[e][s], ENTRIES[e][1], videos, tols, rows=m).sum(0), tols)["curve_f1@5"]
                    for s in seeds_of[e]]
            r[f"{k if k < 3 else '3+'} piece(s) (n={int(m.sum())})"] = msd(vals)
        t5.append(r)
    md += ["## Table 5. Curve F1 @5 px by number of visible pieces (GT)\n", md_table(pd.DataFrame(t5)), ""]

    # ---- 5. per-video curve F1 (seed mean) and outright failures ----
    pv = pd.DataFrame({e: np.mean([C[e][i][:, COUNTS.index("f1a")] / C[e][i][:, COUNTS.index("n")]
                                   for i in range(len(seeds_of[e]))], axis=0) for e in entries}, index=videos)
    pv["n"] = ref_df.groupby("seq").size().reindex(videos)
    pv.to_csv(out / "per_video_f1_seedmean.csv")
    ABLATIONS = ("E2:poly", "E1:post", "E1raw:poly")
    mains = [e for e in entries if e not in ABLATIONS]            # the compared methods (no ablations)
    x = pv[mains]
    gap = x[ref] - x.max(axis=1)
    lines = [f"best: {int((x.idxmax(axis=1) == ref).sum())}/{len(x)}; within 0.01 of best: {int((gap >= -0.01).sum())}"]
    for e in mains:
        lines.append(f"{ENTRIES[e][2]}: per-video range {x[e].min():.3f}–{x[e].max():.3f}")
        if e != ref:
            d = x[ref] - x[e]
            lines.append(f"  ours higher on {int((d > 0).sum())}/{len(x)}, diff {d.min():+.3f}..{d.max():+.3f}, "
                         f"median {d.median():+.3f}")
    for v in videos[gap < -0.01]:
        lines.append(f"  ours trails: {int(pv.loc[v, 'n'])} frames, {gap[v]:+.3f} vs {ENTRIES[x.loc[v].idxmax()][2]}")
    fails = {e: " / ".join(str(int((data[e][s][f"{ENTRIES[e][1]}curve_f1@5"] < 0.1).sum())) for s in seeds_of[e])
             for e in entries}
    lines += [f"outright failures (curve F1@5 < 0.1) per seed — {ENTRIES[e][2]}: {fails[e]}" for e in entries]
    md += ["## Per-video curve F1 @5 px (seed mean) and failures\n", "\n".join(f"- {s}" for s in lines), ""]

    # ---- 6. per-video turning-angle error and wiggle (seed mean) ----
    # per video: per-frame metric averaged over the method's valid frames, per seed, then averaged over seeds.
    # Videos are numbered V1.. by our seed-mean curve F1 (descending), as in fig_per_video / fig_f1_box.
    order = pv[ref].sort_values(ascending=False).index
    vname = {v: f"V{k + 1}" for k, v in enumerate(order)}

    def video_mean(e, k):
        src = ENTRIES[e][1]
        return pd.concat([d.loc[d[f"{src}valid"] == 1].groupby("seq")[f"{src}{k}"].mean().reindex(videos)
                          for d in (data[e][s] for s in seeds_of[e])], axis=1).mean(axis=1)

    v_ok = ref_df.poly_valid == 1
    gt_wig = ref_df.loc[v_ok].groupby("seq")["poly_wiggle_gt_deg"].mean().reindex(videos)
    pv_shape = []
    for k, title, extra in (("turn_err_deg", "Turning-angle error (deg)", None),
                            ("wiggle_deg", "Wiggle (deg; 0 is ideal)", ("Ground truth (annotation noise)", gt_wig))):
        t = pd.DataFrame({ENTRIES[e][2]: video_mean(e, k) for e in mains}, index=videos)
        if extra:
            t[extra[0]] = extra[1]
        pv_shape.append(t.assign(metric=k, n=pv["n"]))
        t = t.loc[order]
        rows6 = [{"Video (frames)": f"{vname[v]} ({int(pv.loc[v, 'n'])})", **{c: f"{t.loc[v, c]:.1f}" for c in t}}
                 for v in order]
        rows6.append({"Video (frames)": "median over videos", **{c: f"{t[c].median():.1f}" for c in t}})
        rows6.append({"Video (frames)": "range", **{c: f"{t[c].min():.1f}–{t[c].max():.1f}" for c in t}})
        best = t[[ENTRIES[e][2] for e in mains]].idxmin(axis=1)
        md += [f"## Table 6{'ab'[len(pv_shape) - 1]}. Per-video {title[0].lower() + title[1:]}, seed mean\n",
               md_table(pd.DataFrame(rows6)),
               f"\nLowest per video: " + ", ".join(f"{ENTRIES[e][2]} {int((best == ENTRIES[e][2]).sum())}"
                                                  for e in mains if (best == ENTRIES[e][2]).any()) + ".\n"]
    pd.concat(pv_shape).to_csv(out / "per_video_shape_seedmean.csv")

    (out / "tables_seeds.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {out / 'tables_seeds.md'}")


if __name__ == "__main__":
    main()
