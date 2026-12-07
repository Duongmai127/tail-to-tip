"""
Compare the ordered visible shaft of several runs (val, multi-seed; outputs of scripts/launch_polyline.sh).

    uv run python scripts/compare_polyline_val.py --root outputs/polyline \
        --runs baseline:post E1:poly E2:poly E4:poly E2:post R1:poly R2:poly R3:poly R4:poly --ref baseline:post

An entry is <run>:<source>. <run> reads <root>/<run>_s<seed>/val_sequences/per_frame.csv for every seed
found; <source> picks the ordered shaft:
  poly   the model's own ordered output (polyline head; shaft fields decoded for arm E1)
  post   the shaft decoded from the model's mask + tail / tip heatmaps with the GT centerline pipeline
         (every model; the only ordered output of the baseline)
So "E2:poly vs baseline:post" asks whether a model built to output the ordered shaft beats a
mask + heatmap model with post-processing; "E2:post vs baseline:post" whether the extra heads
improve the mask / heatmaps themselves.

Prints
  1. mean +- std over seeds: curve F1 at both tolerances (all frames, frames with >= 2 visible
     pieces), chamfer, off-shaft length, order flips, break F1, end-type accuracy, medial-axis
     curvature (pointwise error, total-turn error, wiggle), orientation reversals between frames
  2. B - ref with a 95 % CI from a two-level bootstrap: videos resampled jointly for all entries
     (paired), seeds resampled independently per run
Writes <root>/shaft_seed_summary.csv and <root>/shaft_comparison.csv. Directories other than
<run>_s<seed> (e.g. *.incomplete.* left by a relaunch) are ignored. px are px of the 768-px input.
"""

import argparse
import glob
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

COUNTS = ["n", "f1a", "f1b", "n_multi", "f1a_multi", "chamfer", "fp_len", "flip", "n_oriented",
          "brk_tp", "brk_fp", "brk_fn", "end_ok", "n_end", "curv_err", "curv_n", "turn_err", "wiggle",
          "rev", "pairs"]
SOURCES = {"poly": "poly_", "post": "post_"}
# lower is better for these
LOWER = ("chamfer_px", "fp_len_px", "order_flip_rate", "curv_mae_per_kpx", "turn_err_deg", "wiggle_deg",
         "reversals_per_100")


def video_counts(df: pd.DataFrame, tols, src: str = "poly_") -> pd.DataFrame:
    """Per-video sums of the per-frame shaft metrics of one source (columns <src>*)."""
    c = lambda k: v[f"{src}{k}"]
    df = df.sort_values(["seq", "frame"])
    v = df[df[f"{src}valid"] == 1]
    a, b = f"curve_f1@{tols[0]:g}", f"curve_f1@{tols[1]:g}"
    multi = c("n_pieces_gt") >= 2
    has_end = c("end0_pred") >= 0
    d = pd.DataFrame({"seq": v.seq, "n": 1, "f1a": c(a), "f1b": c(b), "n_multi": multi.astype(int),
                      "f1a_multi": c(a) * multi, "chamfer": c("chamfer_px"), "fp_len": c("fp_len_px"),
                      "flip": c("order_flip").fillna(0), "n_oriented": c("order_flip").notna().astype(int),
                      "brk_tp": c("brk_tp"), "brk_fp": c("brk_fp"), "brk_fn": c("brk_fn"),
                      "end_ok": ((c("end0_pred") == c("end0_gt")).astype(int)
                                 + (c("endK_pred") == c("endK_gt")).astype(int)) * has_end,
                      "n_end": 2 * has_end.astype(int),
                      "curv_err": c("curv_err_sum"), "curv_n": c("curv_n"), "turn_err": c("turn_err_deg"),
                      "wiggle": c("wiggle_deg")})
    out = d.groupby("seq")[COUNTS[:-2]].sum()
    # orientation reversals between consecutive frames (both with a visible needle)
    rev, pairs = {}, {}
    for q, g in df.groupby("seq"):
        f = g["frame"].to_numpy()
        val = g[f"{src}valid"].to_numpy() > 0
        ok = (np.diff(f) == 1) & val[1:] & val[:-1]
        u = g[[f"{src}pK_x", f"{src}pK_y"]].to_numpy() - g[[f"{src}p0_x", f"{src}p0_y"]].to_numpy()
        w = g[[f"{src}gK_x", f"{src}gK_y"]].to_numpy() - g[[f"{src}g0_x", f"{src}g0_y"]].to_numpy()
        r = ((u[1:] * u[:-1]).sum(1) < 0) & ((w[1:] * w[:-1]).sum(1) >= 0)
        rev[q], pairs[q] = int((ok & r).sum()), int(ok.sum())
    out["rev"], out["pairs"] = pd.Series(rev), pd.Series(pairs)
    return out.fillna(0)[COUNTS]


def metrics(c: np.ndarray, tols) -> dict:
    g = lambda name: c[..., COUNTS.index(name)]
    tp, fp, fn = g("brk_tp"), g("brk_fp"), g("brk_fn")
    with np.errstate(invalid="ignore", divide="ignore"):
        return {f"curve_f1@{tols[0]:g}": g("f1a") / g("n"), f"curve_f1@{tols[1]:g}": g("f1b") / g("n"),
                f"curve_f1@{tols[0]:g}_multi": g("f1a_multi") / g("n_multi"),
                "chamfer_px": g("chamfer") / g("n"), "fp_len_px": g("fp_len") / g("n"),
                "order_flip_rate": g("flip") / g("n_oriented"), "break_f1": 2 * tp / (2 * tp + fp + fn),
                "end_type_acc": g("end_ok") / g("n_end"),
                "curv_mae_per_kpx": 1000 * g("curv_err") / g("curv_n"), "turn_err_deg": g("turn_err") / g("n"),
                "wiggle_deg": g("wiggle") / g("n"), "reversals_per_100": 100 * g("rev") / g("pairs")}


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
    p.add_argument("--runs", nargs="*", default=["baseline:post", "E1:poly", "E2:poly", "E4:poly", "E2:post",
                                                  "R1:poly", "R2:poly", "R3:poly", "R4:poly"])
    p.add_argument("--ref", default=None, help="reference entry for the differences (default: the first)")
    p.add_argument("--tols", nargs=2, type=float, default=[5.0, 10.0])
    p.add_argument("--boot", type=int, default=5000)
    p.add_argument("--split", default="val", choices=["val", "test"],
                   help="reads <run>_s<seed>/<split>_sequences/per_frame.csv (scripts/run_baseline_test.sh: test)")
    a = p.parse_args()
    root, tols = Path(a.root), a.tols
    warnings.filterwarnings("ignore", "Mean of empty slice")       # e.g. end types of E1 (none)

    counts, seeds, rows, videos = {}, {}, [], None
    for entry in a.runs:
        run, _, source = entry.partition(":")
        if source not in SOURCES:
            raise SystemExit(f"{entry}: expected <run>:poly or <run>:post")
        src = SOURCES[source]
        mats = []
        for seed, d in seed_dirs(root, run):
            f = Path(d) / f"{a.split}_sequences" / "per_frame.csv"
            if not f.exists():
                print(f"skip {d}: no {f.relative_to(d)}")
                continue
            df = pd.read_csv(f)
            if f"{src}valid" not in df:
                print(f"skip {entry} seed {seed}: no {src}* columns")
                continue
            vc = video_counts(df, tols, src)
            videos = vc.index if videos is None else videos
            vc = vc.reindex(videos).fillna(0)
            mats.append(vc.to_numpy(float))
            seeds.setdefault(entry, []).append(seed)
            rows.append({"entry": entry, "seed": seed, **metrics(vc.to_numpy(float).sum(0), tols)})
        if mats:
            counts[entry] = np.stack(mats)
    entries = [e for e in a.runs if e in counts]
    if not entries:
        raise SystemExit("no runs with ordered-shaft columns found")
    S = pd.DataFrame(rows)
    tag = "" if a.split == "val" else f"_{a.split}"                # val keeps the old file names
    S.to_csv(root / f"shaft_seed_summary{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    cols = [c for c in S.columns if c not in ("entry", "seed")]
    g = S.groupby("entry")[cols]
    t = (g.mean().map(lambda v: f"{v:.4f}") + " ± " + g.std().map(lambda v: f"{v:.4f}")).T[entries]
    print(f"1. {a.split} ordered-shaft metrics, mean ± std over seeds ({', '.join(f'{e}: {seeds[e]}' for e in entries)})")
    print(t.to_string())

    ref = a.ref or entries[0]
    if ref not in counts:
        raise SystemExit(f"reference {ref} has no results")
    rng = np.random.default_rng(0)
    V = len(videos)
    vid = rng.integers(0, V, (a.boot, V))

    def boot(e):
        c = counts[e]
        sd = rng.integers(0, c.shape[0], (a.boot, c.shape[0]))
        m = metrics(c[sd[:, :, None], vid[:, None, :]].sum(2), tols)
        return {k: np.nanmean(v, 1) for k, v in m.items()}

    B = {e: boot(e) for e in entries}
    point = {e: {k: np.nanmean(v) for k, v in metrics(counts[e].sum(1), tols).items()} for e in entries}
    keys = [f"curve_f1@{tols[0]:g}", f"curve_f1@{tols[0]:g}_multi", "break_f1", "curv_mae_per_kpx", "turn_err_deg",
            "wiggle_deg", "order_flip_rate", "reversals_per_100"]
    out = []
    print(f"\n2. B - {ref}, 95 % CI (videos paired, seeds independent, {a.boot}x); * = CI excludes 0")
    for e in entries:
        if e == ref:
            continue
        parts = []
        for k in keys:
            dv = B[e][k] - B[ref][k]
            d0 = point[e][k] - point[ref][k]
            lo, hi = np.nanpercentile(dv, [2.5, 97.5])
            out.append({"A": ref, "B": e, "metric": k, "delta": d0, "ci_lo": lo, "ci_hi": hi})
            parts.append(f"{k} {d0:+.4f} [{lo:+.4f},{hi:+.4f}]{'*' if lo > 0 or hi < 0 else ' '}")
        print(f"   {e:14s} | " + " | ".join(parts[:4]))
        print(f"   {'':14s} | " + " | ".join(parts[4:]))
    print(f"   lower is better: {', '.join(LOWER)}")
    pd.DataFrame(out).to_csv(root / f"shaft_comparison{tag}.csv", index=False)
    print(f"\nwrote {root / f'shaft_seed_summary{tag}.csv'}, {root / f'shaft_comparison{tag}.csv'}")


if __name__ == "__main__":
    main()
