"""
Train / val / test JSONs from the eligible frames, split by sequence (configs/local/splits.yaml).

A frame goes into a split when it is
  * in eligible_frames.json (select_mask_pieces.py: keypoints on the kept mask pieces, no
    tiny keypoint piece, not in a manual ignore range),
  * not ignored in centerline_points.json (sample_centerline_points.py: centerline does not
    run past a visible tip / tail), and
  * not in any range of configs/local/ignore_frames.yaml as it is now (manual and auto entries).

Each record keeps the fields NeedleDataset already reads (video_name, frame_id, type,
frame_path, mask_path, kp_source, tail_coords, tip_coords, tail_occluded, tip_occluded) plus
the raw mask, the kept-piece seeds and the centerline points. mask_path is the filtered mask
(at most 3 kept pieces) when it was written, else the raw mask; then use keep_seeds with
select_mask_pieces.keep_pieces() to filter it.

    python scripts/make_splits.py --out splits/eligible

Writes <out>/{train,val,test}.json (lists of records) and <out>/summary.json (counts per
split and sequence, frames dropped by reason, settings).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from curved_needle_tracking import frame_ignore

SPLITS = ("train", "val", "test")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eligible", type=Path, default=Path("outputs/mask_pieces/eligible_frames.json"))
    p.add_argument("--centerlines", type=Path, default=Path("outputs/centerline_points/centerline_points.json"))
    p.add_argument("--ignore-config", type=Path, default=Path("configs/local/ignore_frames.yaml"))
    p.add_argument("--split-config", type=Path, default=Path("configs/local/splits.yaml"))
    p.add_argument("--out", type=Path, default=Path("splits/eligible"))
    p.add_argument("--min-seq-frames", type=int, default=0,
                   help="drop sequences with fewer eligible frames than this (from every split)")
    args = p.parse_args()

    elig_doc = json.loads(args.eligible.read_text())
    elig = {(e["seq"], e["frame"]): e for e in elig_doc["frames"]}
    cl = {(r["seq"], r["frame"]): r for r in json.loads(args.centerlines.read_text())["frames"]}
    ignore = frame_ignore.to_ranges_dict(frame_ignore.load_entries(args.ignore_config))   # all entries
    split_cfg = yaml.safe_load(args.split_config.read_text())
    seq_split = {s: name for name in ("val", "test") for s in split_cfg.get(name) or []}

    all_seqs = {s for s, _ in elig}
    unknown = sorted(set(seq_split) - all_seqs)
    if unknown:
        print(f"warning: split config names sequences without eligible frames: {unknown}")
    dup = [s for s, n in Counter(split_cfg.get("val", []) + split_cfg.get("test", [])).items() if n > 1]
    if dup:
        raise SystemExit(f"sequences in both val and test: {dup}")

    out = defaultdict(list)
    dropped = Counter()
    for key in sorted(elig):
        e, c = elig[key], cl.get(key)
        seq, frame = key
        if c is None:
            dropped["no_centerline_record"] += 1
            continue
        if c["ignore"]:
            for r in c["reasons"]:
                dropped[r] += 1
            continue
        if frame_ignore.is_ignored(seq, frame, ignore):
            dropped["ignore_frames.yaml"] += 1
            continue
        fm = e.get("filtered_mask_path")
        has_fm = bool(fm) and Path(fm).exists()      # else raw mask (+ keep_seeds), see summary
        fm = str(Path(fm).resolve()) if has_fm else fm   # absolute: usable from any working dir
        tail, tip = e.get("tail"), e.get("tip")
        out[seq_split.get(seq, "train")].append({
            # fields NeedleDataset reads
            "video_name": seq,
            "frame_id": frame,
            "type": "original",
            "frame_path": e["frame_path"],
            "mask_path": fm if has_fm else e["mask_path"],
            "kp_source": str(Path(e["mask_path"]).parents[1] / "keypoints.json"),
            "tail_coords": tail,
            "tip_coords": tip,
            "tail_occluded": tail is None,          # not visible (flagged occluded or no label)
            "tip_occluded": tip is None,
            # extras
            "raw_mask_path": e["mask_path"],
            "mask_filtered": has_fm,
            "keep_seeds": e["keep_seeds"],
            "n_mask_pieces": e["n_kept"],
            "oriented": c.get("oriented", False),   # False: no visible keypoint, point order arbitrary
            "half_width_px": c.get("half_width_px"),
            "centerline_points": c.get("points"),   # tail -> tip; [0] = tail / [-1] = tip when visible
            "centerline_piece_index": c.get("piece_index"),
            "centerline_length_px": c.get("length_px"),
        })

    small = {}
    if args.min_seq_frames > 0:
        for name in SPLITS:
            counts = Counter(r["video_name"] for r in out[name])
            drop = {q: n for q, n in counts.items() if n < args.min_seq_frames}
            small.update({q: {"split": name, "frames": n} for q, n in drop.items()})
            out[name] = [r for r in out[name] if r["video_name"] not in drop]
        for q, d in sorted(small.items()):
            print(f"dropped {q} ({d['split']}, {d['frames']} frames < {args.min_seq_frames})")

    args.out.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        (args.out / f"{name}.json").write_text(json.dumps(out[name], indent=1))

    def stats(recs):
        return {"frames": len(recs), "sequences": len({r["video_name"] for r in recs}),
                "tip_visible": sum(not r["tip_occluded"] for r in recs),
                "tail_visible": sum(not r["tail_occluded"] for r in recs),
                "not_oriented": sum(not r["oriented"] for r in recs),
                "raw_mask_fallback": sum(not r["mask_filtered"] for r in recs)}

    summary = {
        "sources": {k: str(v) for k, v in vars(args).items()},
        "n_eligible_in": len(elig),
        "dropped": dict(dropped),
        "min_seq_frames": args.min_seq_frames,
        "dropped_small_sequences": small,
        "splits": {n: stats(out[n]) for n in SPLITS},
        "sequences": {n: dict(sorted(Counter(r["video_name"] for r in out[n]).items())) for n in SPLITS},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for n in SPLITS:
        print(f"{n:5s} {summary['splits'][n]}")
    print(f"dropped: {dict(dropped)}")
    print(f"wrote {args.out}/{{train,val,test}}.json and summary.json")


if __name__ == "__main__":
    main()
