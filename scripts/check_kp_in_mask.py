"""
Check that every visible GT needle tip / tail keypoint lies inside the needle mask,
and write a master JSON saying which frames make it into the final dataset.

Walks every sequence (any directory holding a keypoints.json) under --data-root,
skipping the subdirectories in --exclude (More_keypoints by default). A sequence is
    <seq>/keypoints.json
    <seq>/frames/<frame>.jpg|png
    <seq>/masks/frame_<frame>_needle_mask.png

Per frame:
  1. a keypoint is visible when its coords are present and its occluded flag is false.
     The flag is read from occluded["tip"/"tail"] or occluded["needle_tip"/"needle_tail"]
     (both conventions exist); a missing flag means visible. Null coords = not labeled.
  2. a visible keypoint passes when it is within --tol px of a mask pixel
     (tol 0: the rounded keypoint pixel itself must be in the mask). Out-of-image
     keypoints fail.
  3. the frame is included only if it has a mask and every visible keypoint passes.
     Exclusion reasons: no_mask, tip_outside_mask, tail_outside_mask.

    python scripts/check_kp_in_mask.py --out outputs/kp_in_mask

Writes
  <out>/kp_in_mask_report.json   summary, per-session / per-sequence stats,
                                 included frames per sequence, excluded frames with
                                 reasons and keypoint distances to the mask
  <out>/overlays/{included,excluded}/<seq>__<frame>.jpg
                                 mask outline (green), visible tip (cyan) / tail
                                 (yellow); a keypoint outside the mask is drawn red
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

DATA_ROOT = (
    "/cranberry-2/ARPA-H/Vanderbilt/Suturing Task 3.7/"
    "Annotated Suturing Perception Training Data/Data for Training"
)
KPS = ("tip", "tail")
COLORS = {"tip": (255, 255, 0), "tail": (0, 255, 255), "bad": (0, 0, 255), "mask": (0, 255, 0)}


def find_sequences(root: Path, exclude: list[str]) -> list[Path]:
    seqs = []
    for kp_file in sorted(root.rglob("keypoints.json")):
        rel = kp_file.relative_to(root)
        if rel.parts[0] in exclude:
            continue
        seqs.append(kp_file.parent)
    return seqs


def is_occluded(occ: dict | None, kp: str) -> bool:
    if not occ:
        return False
    for key in (kp, f"needle_{kp}"):
        if key in occ:
            return bool(occ[key])
    return False


def find_frame(seq: Path, frame: str) -> Path | None:
    for ext in (".jpg", ".png"):
        p = seq / "frames" / f"{frame}{ext}"
        if p.exists():
            return p
    return None


def mask_path(seq: Path, frame: str) -> Path:
    return seq / "masks" / f"frame_{frame}_needle_mask.png"


def check_frame(seq: Path, frame: str, ann: dict, tol: float) -> dict:
    """Per-frame record: visibility, distance to mask, pass / fail per keypoint."""
    rec = {"frame": frame, "has_mask": False, "kps": {}, "reasons": []}
    mp = mask_path(seq, frame)
    mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
    dist = None
    if mask is not None:
        rec["has_mask"] = True
        mask = mask > 0
        rec["mask_area_px"] = int(mask.sum())
        # distance from every pixel to the nearest mask pixel (0 inside the mask)
        dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)

    for kp in KPS:
        xy = ann.get(f"needle_{kp}")
        occluded = is_occluded(ann.get("occluded"), kp)
        info = {"xy": xy, "occluded": occluded, "visible": xy is not None and not occluded}
        if info["visible"] and dist is not None:
            x, y = int(round(xy[0])), int(round(xy[1]))
            h, w = dist.shape
            if 0 <= x < w and 0 <= y < h:
                d = float(dist[y, x])
                info["dist_to_mask_px"] = round(d, 2)
                info["in_mask"] = d <= tol
            else:
                info["dist_to_mask_px"] = None
                info["in_mask"] = False
                info["out_of_image"] = True
            if not info["in_mask"]:
                rec["reasons"].append(f"{kp}_outside_mask")
        rec["kps"][kp] = info

    if not rec["has_mask"]:
        rec["reasons"].insert(0, "no_mask")
    rec["included"] = not rec["reasons"]
    return rec


def check_sequence(args: tuple[Path, Path, float]) -> dict:
    root, seq, tol = args
    frames = json.loads((seq / "keypoints.json").read_text()).get("frames", {})
    records = [check_frame(seq, f, ann, tol) for f, ann in sorted(frames.items())]
    return {"seq": str(seq.relative_to(root)), "records": records}


def sequence_stats(records: list[dict]) -> dict:
    reasons = Counter(r for rec in records for r in rec["reasons"])
    vis = Counter()
    for rec in records:
        for kp, info in rec["kps"].items():
            vis[f"{kp}_labeled"] += info["xy"] is not None
            vis[f"{kp}_occluded"] += info["xy"] is not None and info["occluded"]
            vis[f"{kp}_visible"] += info["visible"]
            vis[f"{kp}_visible_checked"] += "in_mask" in info
            vis[f"{kp}_visible_in_mask"] += info.get("in_mask", False)
    n = len(records)
    n_inc = sum(rec["included"] for rec in records)
    return {
        "n_frames": n,
        "n_included": n_inc,
        "n_excluded": n - n_inc,
        "included_frac": round(n_inc / n, 4) if n else None,
        "n_frames_with_mask": sum(rec["has_mask"] for rec in records),
        "exclusion_reasons": dict(reasons),
        "keypoints": dict(vis),
    }


def draw_overlay(root: Path, seq: str, rec: dict, out_path: Path) -> bool:
    seq_dir = root / seq
    fp = find_frame(seq_dir, rec["frame"])
    if fp is None:
        return False
    img = cv2.imread(str(fp))
    mp = mask_path(seq_dir, rec["frame"])
    if mp.exists():
        mask = (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, contours, -1, COLORS["mask"], 2)
    for kp, info in rec["kps"].items():
        if not info["visible"]:
            continue
        x, y = int(round(info["xy"][0])), int(round(info["xy"][1]))
        color = COLORS[kp] if info.get("in_mask", True) else COLORS["bad"]
        cv2.circle(img, (x, y), 8, color, 2)
        cv2.circle(img, (x, y), 2, color, -1)
        label = kp if "dist_to_mask_px" not in info else f"{kp} d={info['dist_to_mask_px']}"
        cv2.putText(img, label, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    status = "INCLUDED" if rec["included"] else "EXCLUDED: " + ", ".join(rec["reasons"])
    cv2.putText(img, f"{seq} / {rec['frame']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img, status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0) if rec["included"] else (0, 0, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=Path(DATA_ROOT))
    p.add_argument("--exclude", nargs="*", default=["More_keypoints"],
                   help="top-level subdirectories of --data-root to skip")
    p.add_argument("--out", type=Path, default=Path("outputs/kp_in_mask"))
    p.add_argument("--tol", type=float, default=0.0,
                   help="max distance (px) from a visible keypoint to the mask to still count as inside")
    p.add_argument("--n-overlays", type=int, default=10,
                   help="overlays to draw for each of included / excluded (excluded with a mask first)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    root = args.data_root
    seqs = find_sequences(root, args.exclude)
    print(f"{len(seqs)} sequences under {root} (skipping {args.exclude})")

    with Pool(args.workers) as pool:
        results = list(tqdm(pool.imap(check_sequence, [(root, s, args.tol) for s in seqs]), total=len(seqs)))

    all_records = [rec for r in results for rec in r["records"]]
    per_seq, per_session, included, excluded = {}, {}, {}, []
    for r in results:
        per_seq[r["seq"]] = sequence_stats(r["records"])
        included[r["seq"]] = [rec["frame"] for rec in r["records"] if rec["included"]]
        excluded += [{"seq": r["seq"], **rec} for rec in r["records"] if not rec["included"]]
    for session in sorted({Path(s).parts[0] for s in per_seq}):
        recs = [rec for r in results if Path(r["seq"]).parts[0] == session for rec in r["records"]]
        per_session[session] = {"n_sequences": sum(Path(s).parts[0] == session for s in per_seq),
                                **sequence_stats(recs)}

    report = {
        "data_root": str(root),
        "excluded_subdirs": args.exclude,
        "criteria": {
            "visible": "needle_tip / needle_tail coords present and occluded flag false (missing flag = visible)",
            "in_mask": f"distance from rounded keypoint pixel to nearest needle-mask pixel <= {args.tol} px",
            "included": "frame has a needle mask and every visible keypoint is in the mask",
        },
        "summary": {"n_sequences": len(seqs), **sequence_stats(all_records)},
        "per_session": per_session,
        "per_sequence": per_seq,
        "included_frames": included,
        "excluded_frames": excluded,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "kp_in_mask_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    # overlays: random included frames, and excluded frames that failed the mask check
    # (no_mask frames have nothing to outline, so they only fill leftover slots)
    rng = random.Random(args.seed)
    inc = [{"seq": r["seq"], **rec} for r in results for rec in r["records"] if rec["included"]]
    exc_kp = [e for e in excluded if e["has_mask"]]
    exc_nomask = [e for e in excluded if not e["has_mask"]]
    picks = {
        "included": rng.sample(inc, min(args.n_overlays, len(inc))),
        "excluded": rng.sample(exc_kp, min(args.n_overlays, len(exc_kp))),
    }
    picks["excluded"] += rng.sample(exc_nomask, min(args.n_overlays - len(picks["excluded"]), len(exc_nomask)))
    n_drawn = 0
    for kind, recs in picks.items():
        for rec in recs:
            name = f"{rec['seq'].replace('/', '__').replace(' ', '_')}__{rec['frame']}.jpg"
            n_drawn += draw_overlay(root, rec["seq"], rec, args.out / "overlays" / kind / name)

    s = report["summary"]
    print(f"frames: {s['n_frames']}  included: {s['n_included']}  excluded: {s['n_excluded']}")
    print(f"exclusion reasons: {s['exclusion_reasons']}")
    print(f"wrote {report_path} and {n_drawn} overlays to {args.out / 'overlays'}")


if __name__ == "__main__":
    main()
