"""
Offline sweep of the endpoint-geometry visibility gate (cfg.endpoint_gate_px) on a saved
evaluate.py table: a tail / tip counts as present only if its heatmap argmax lies within R ref px
of a skeleton endpoint of the predicted mask. No model pass: reads <run>/<split>_sequences/per_frame.csv
(written by the current evaluation code, which stores <kp>_end_dist).

    python scripts/sweep_endpoint_gate.py --config configs/local/final.yaml \
        --run outputs/compare_dino/baseline --split val --radii 0 4 6 8 12 16 24
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from curved_needle_tracking.config import Config, add_config_args
from curved_needle_tracking.evaluation import add_endpoint_errors, decide_visibility, frame_summary, per_sequence, temporal_summary

KEYS = ["tip_false_rate", "tip_miss_rate", "tail_false_rate", "tail_miss_rate", "tip_f1", "tail_f1",
        "tip_pck@4", "tail_pck@4", "identity_error_rate"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--radii", nargs="+", type=float, default=[0, 4, 6, 8, 12, 16, 24])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = Config.load(a.config, a.overrides)
    raw = pd.read_csv(Path(a.run) / f"{a.split}_sequences" / "per_frame.csv")
    if "tip_end_dist" not in raw.columns:
        raise SystemExit("per_frame.csv has no <kp>_end_dist: re-run evaluate.py with the current code")
    rows = []
    for r in a.radii:
        cfg.endpoint_gate_px = r
        df = decide_visibility(raw, cfg)
        df, e = add_endpoint_errors(df, cfg)
        s = frame_summary(df, e, cfg)
        t = temporal_summary(per_sequence(df))
        rows.append({"endpoint_gate_px": r, **{k: s[k] for k in KEYS},
                     "tip_toggles_per_100": t["tip_presence_toggles_per_100_pairs"],
                     "tail_toggles_per_100": t["tail_presence_toggles_per_100_pairs"]})
    out = pd.DataFrame(rows)
    pct = {c: 100 * out[c] for c in out.columns if c.endswith("_rate")}
    n_hidden = {k: int((raw[f"{k}_visible"] == 0).sum()) for k in ("tip", "tail")}
    print(f"{a.split}: {len(raw)} frames, hidden tip {n_hidden['tip']}, hidden tail {n_hidden['tail']} "
          f"(rates in %; 0 = gate off)")
    print(out.assign(**pct).round(3).to_string(index=False))
    if a.out:
        out.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
