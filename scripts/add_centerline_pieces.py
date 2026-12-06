"""
Add the dense per-piece centerline polylines of sample_centerline_points.py (--piece-step) to
existing split JSONs, without changing which frames are in them.

    python scripts/sample_centerline_points.py --out outputs/centerline_pieces --piece-step 4 \
        --no-update-ignore --n-overlays 0
    python scripts/add_centerline_pieces.py --centerlines outputs/centerline_pieces/centerline_points.json \
        --splits-dir splits/final --out splits/final_pieces

Each record gets "centerline_pieces": list of polylines (tail -> tip order, original image px),
one per visible piece, with exact ends. As a check that the regenerated centerlines are the
ones the split was made from, the new "points" must match the record's centerline_points
(max deviation --max-dev px); records that do not match keep no pieces and are counted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--centerlines", type=Path, required=True)
    p.add_argument("--splits-dir", type=Path, default=Path("splits/final"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-dev", type=float, default=0.05, help="px; regenerated vs stored centerline points")
    args = p.parse_args()

    recs = {(r["seq"], r["frame"]): r for r in json.loads(args.centerlines.read_text())["frames"]}
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in SPLITS:
        src = args.splits_dir / f"{name}.json"
        if not src.exists():
            continue
        data = json.loads(src.read_text())
        n_ok, missing, mismatch = 0, 0, 0
        for r in data:
            c = recs.get((r["video_name"], r["frame_id"]))
            if c is None or "pieces" not in c:
                missing += 1
                r["centerline_pieces"] = None
                continue
            a, b = np.asarray(r["centerline_points"] or []), np.asarray(c.get("points") or [])
            if a.shape != b.shape or (a.size and np.abs(a - b).max() > args.max_dev):
                mismatch += 1
                r["centerline_pieces"] = None
                continue
            r["centerline_pieces"] = c["pieces"]
            n_ok += 1
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=1))
        summary[name] = {"frames": len(data), "with_pieces": n_ok, "missing": missing, "points_mismatch": mismatch}
        print(f"{name:5s} {summary[name]}")
    (args.out / "summary.json").write_text(json.dumps({"source_splits": str(args.splits_dir),
                                                       "centerlines": str(args.centerlines),
                                                       "splits": summary}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
