"""
Compare the tail / tip and mask metrics of multi-seed val evaluations (outputs of scripts/launch_polyline.sh;
the ordered shaft: scripts/compare_polyline_val.py).

    uv run python scripts/compare_seeds_val.py --root outputs/polyline --runs baseline E1 E2 E4 [--boot 5000]

Reads <root>/<run>_s<seed>/val_sequences/per_frame.csv (final rule: heatmap peak > 0.3, majority over 5).
Prints
  1. mean +- std over seeds of the main metrics, and the per-seed values of the headline metrics
  2. per-video errors (tip / tail false + missed, Dice), averaged over seeds
  3. pairwise differences (B - A) of the seed-mean metric with a 95 % CI from a two-level bootstrap:
     videos resampled jointly for both configs (paired), seeds resampled independently per config
     (seed k of one config has nothing to do with seed k of another)
Writes <root>/seed_summary.csv (one row per run x seed) and <root>/seed_comparison.csv.
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

KP = ("tail", "tip")
COUNTS = [f"{k}_{c}" for k in KP for c in ("tp", "fp", "fn", "false", "hidden", "miss", "vis")] + ["dice_sum", "n"]


def video_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per-video sums from which every metric below can be recomputed on any resample of videos."""
    d = pd.DataFrame({"seq": df.seq, "dice_sum": df.mask_dice, "n": 1})
    for k in KP:
        hid, vis = df[f"{k}_visible"] == 0, df[f"{k}_visible"] == 1
        d[f"{k}_tp"], d[f"{k}_fp"], d[f"{k}_fn"] = df[f"{k}_tp"], df[f"{k}_fp"], df[f"{k}_fn"]
        d[f"{k}_false"] = (hid & (df[f"{k}_present"] == 1)).astype(int)   # predicted visible while hidden
        d[f"{k}_hidden"] = hid.astype(int)
        d[f"{k}_miss"] = (vis & (df[f"{k}_present"] == 0)).astype(int)    # predicted hidden while visible
        d[f"{k}_vis"] = vis.astype(int)
    return d.groupby("seq")[COUNTS].sum()


def metrics(c: np.ndarray) -> dict:
    """c: summed COUNTS (last axis) -> metric dict (works on arrays with leading batch axes)."""
    g = lambda name: c[..., COUNTS.index(name)]
    out = {"dice": g("dice_sum") / g("n")}
    for k in KP:
        tp, fp, fn = g(f"{k}_tp"), g(f"{k}_fp"), g(f"{k}_fn")
        out[f"{k}_f1"] = 2 * tp / (2 * tp + fp + fn)
        out[f"{k}_false_rate"] = g(f"{k}_false") / np.maximum(g(f"{k}_hidden"), 1)
        out[f"{k}_miss_rate"] = g(f"{k}_miss") / np.maximum(g(f"{k}_vis"), 1)
    out["kp_f1_mean"] = (out["tail_f1"] + out["tip_f1"]) / 2
    return out



def seed_dirs(root: Path, run: str) -> list[tuple[int, str]]:
    """(seed, dir) of <root>/<run>_s<seed>, sorted by seed; skips anything else (e.g. *.incomplete.* left by a
    relaunch)."""
    out = []
    for d in glob.glob(str(root / f"{run}_s*")):
        m = re.fullmatch(r"_s(\d+)", Path(d).name[len(run):])
        if m:
            out.append((int(m.group(1)), d))
    return sorted(out)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/polyline")
    p.add_argument("--runs", nargs="*", default=["baseline", "E1", "E2", "E4"])
    p.add_argument("--boot", type=int, default=5000)
    a = p.parse_args()
    root = Path(a.root)

    # ---- load: counts[run] -> array (seeds, videos, COUNTS); plus summary json for extra metrics
    counts, seeds, summ = {}, {}, []
    videos = None
    for r in a.runs:
        mats = []
        for s, d in seed_dirs(root, r):
            df = pd.read_csv(f"{d}/val_sequences/per_frame.csv")
            vc = video_counts(df)
            videos = vc.index if videos is None else videos
            assert list(vc.index) == list(videos), d
            mats.append(vc.to_numpy(float)); seeds.setdefault(r, []).append(s)
            sj = json.load(open(f"{d}/val_eval/summary_metrics.json"))
            summ.append({"run": r, "seed": s, **{k: v for k, v in metrics(vc.to_numpy(float).sum(0)).items()},
                         **{k: sj[k] for k in ("tail_loc_err_med", "tip_loc_err_med", "tail_pck@2", "tip_pck@2",
                                               "mask_cl_dice", "identity_error_rate")}})
        counts[r] = np.stack(mats)
    S = pd.DataFrame(summ)
    S.to_csv(root / "seed_summary.csv", index=False)
    pd.set_option("display.width", 250)

    # ---- 1. mean +- std over seeds
    cols = ["dice", "tail_f1", "tip_f1", "kp_f1_mean", "tip_false_rate", "tip_miss_rate", "tail_false_rate",
            "tail_miss_rate", "tail_loc_err_med", "tip_loc_err_med", "tail_pck@2", "tip_pck@2", "mask_cl_dice"]
    g = S.groupby("run")[cols]
    t = (g.mean().map(lambda v: f"{v:.4f}") + " ± " + g.std().map(lambda v: f"{v:.4f}")).T[a.runs]
    print(f"1. val, mean ± std over seeds ({', '.join(f'{r}: {seeds[r]}' for r in a.runs)})")
    print(t.to_string())
    print("\n   per seed:")
    print(S.pivot(index="seed", columns="run", values=["tip_f1", "tail_f1", "dice"])
          .reindex(columns=a.runs, level=1).round(4).to_string())

    # ---- 2. per-video, averaged over seeds
    short = [v.split("/")[-1] for v in videos]
    nv = {v: int(x) for v, x in zip(short, counts[a.runs[0]][0][:, COUNTS.index("n")])}
    print(f"\n2. per video, mean over seeds (frames per video: {nv})")
    for name, col in [("tip false (tip hidden, predicted visible)", "tip_false"),
                      ("tip missed (visible, predicted hidden)", "tip_miss"),
                      ("tip FP (false + wrong place)", "tip_fp"), ("tip FN (missed + wrong place)", "tip_fn"),
                      ("tail FP", "tail_fp"), ("tail FN", "tail_fn")]:
        i = COUNTS.index(col)
        tt = pd.DataFrame({r: counts[r][:, :, i].mean(0) for r in a.runs}, index=short).T
        tt = tt.assign(TOTAL=tt.sum(axis=1))
        print(f"\n   {name}"); print(tt.round(1).to_string())
    i, n = COUNTS.index("dice_sum"), COUNTS.index("n")
    tt = pd.DataFrame({r: (counts[r][:, :, i] / counts[r][:, :, n]).mean(0) for r in a.runs}, index=short).T
    print("\n   Dice"); print(tt.round(3).to_string())

    # ---- 3. pairwise, two-level bootstrap
    rng = np.random.default_rng(0)
    V = len(videos)
    vid = rng.integers(0, V, (a.boot, V))
    def boot(r):
        c = counts[r]; ns = c.shape[0]
        sd = rng.integers(0, ns, (a.boot, ns))
        # (boot, seeds, videos, counts) -> sum over resampled videos -> metrics per seed -> mean over seeds
        sel = c[sd[:, :, None], vid[:, None, :]]
        m = metrics(sel.sum(2))
        return {k: v.mean(1) for k, v in m.items()}
    B = {r: boot(r) for r in a.runs}
    point = {r: {k: v.mean() for k, v in metrics(counts[r].sum(1)).items()} for r in a.runs}
    pairs = [(a.runs[0], r) for r in a.runs[1:]]
    rows = []
    keys = ["tip_f1", "tail_f1", "dice", "tip_false_rate", "tip_miss_rate"]
    print(f"\n3. B - A of the seed-mean metric, 95 % CI (bootstrap: videos paired, seeds independent, {a.boot}x)")
    for A_, B_ in pairs:
        parts = []
        for k in keys:
            dv = B[B_][k] - B[A_][k]; d0 = point[B_][k] - point[A_][k]
            lo, hi = np.percentile(dv, [2.5, 97.5]); pg = np.mean(dv > 0)
            rows.append({"A": A_, "B": B_, "metric": k, "delta": d0, "ci_lo": lo, "ci_hi": hi, "p_B_gt_A": pg})
            flag = "*" if lo > 0 or hi < 0 else " "
            parts.append(f"{k} {d0:+.4f} [{lo:+.4f},{hi:+.4f}]{flag}")
        print(f"   {B_:18s} - {A_:18s} | " + " | ".join(parts))
    print("   * = CI excludes 0. For *_false_rate / *_miss_rate lower is better.")
    pd.DataFrame(rows).to_csv(root / "seed_comparison.csv", index=False)
    print(f"\nwrote {root / 'seed_summary.csv'}, {root / 'seed_comparison.csv'}")


if __name__ == "__main__":
    main()
