"""
Side-by-side table of evaluate.py results (frame-level summary + temporal measures).

    python scripts/compare_summaries.py --split val \
        --run baseline=outputs/compare_dino/baseline --run gated=outputs/compare_dino/teacher_gate \
        --out outputs/compare_dino/val_table.csv

Each run dir holds <split>_eval/summary_metrics.json and <split>_sequences/summary.json.
Rates are printed in %, pixel errors in px of a 512-px input.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROWS = [  # (key, label, higher is better)
    ("mask_dice", "mask Dice", True),
    ("mask_dice_tol", "mask Dice (edge-tolerant)", True),
    ("mask_precision", "mask precision", True),
    ("mask_recall", "mask recall", True),
    ("mask_cl_dice", "mask clDice", True),
    ("tail_f1", "tail F1", True),
    ("tip_f1", "tip F1", True),
    ("tail_pck@4", "tail PCK@4", True),
    ("tip_pck@4", "tip PCK@4", True),
    ("tail_false_rate", "tail false (hidden but reported) %", False),
    ("tip_false_rate", "tip false (hidden but reported) %", False),
    ("tail_miss_rate", "tail missed %", False),
    ("tip_miss_rate", "tip missed %", False),
    ("identity_error_rate", "identity error %", False),
    ("flip_rate", "tip/tail flip %", False),
    ("t:identity_episodes_per_1000_frames", "identity episodes / 1000 frames", False),
    ("t:tip_presence_toggles_per_100_pairs", "tip visibility toggles / 100 pairs", False),
    ("t:tail_presence_toggles_per_100_pairs", "tail visibility toggles / 100 pairs", False),
    ("t:tip_jitter_px_mean", "tip jitter px", False),
]


def load(run_dir: Path, split: str) -> dict:
    s = json.loads((run_dir / f"{split}_eval" / "summary_metrics.json").read_text())
    t = json.loads((run_dir / f"{split}_sequences" / "summary.json").read_text())["temporal"]
    return {**s, **{f"t:{k}": v for k, v in t.items()}, "rule": s.get("visibility_rule", "")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = {n: load(Path(d), a.split) for n, d in (r.split("=", 1) for r in a.run)}
    rows = []
    for key, label, _ in ROWS:
        row = {"metric": label}
        for n, r in runs.items():
            v = r.get(key, float("nan"))
            row[n] = 100 * v if label.endswith("%") else v
        rows.append(row)
    df = pd.DataFrame(rows).set_index("metric")
    base = list(runs)[0]
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())
    print(f"\n(first column '{base}' is the reference)")
    for n, r in runs.items():
        print(f"  {n}: {r['rule']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out)


if __name__ == "__main__":
    main()
