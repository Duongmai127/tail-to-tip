"""
Per needle mask, keep at most --max-keep (default 3) connected pieces: pieces that contain
a visible tip / tail keypoint first, then the largest of the rest. The first --always-keep
(default 2) are kept whatever their size; any further piece only if its area is at least
--extra-min-area px (default 100). Pieces holding a keypoint are always kept, except that a
piece holding the tip or tail with an area below --min-kp-piece-area px (default 50) is
removed (status "kp_piece_removed": the keypoint is then off the mask, so the frame is not
eligible). Everything else (annotator specks, stray strokes) is listed as dropped. The masks
themselves are not changed unless --write-masks is given; the CSV records which pieces to
keep so a dataset can apply it.

Eligible frames (written to <out>/eligible_frames.json): status "ok" (every visible keypoint
on a kept piece, no keypoint piece removed) and not in a range of --ignore-config
(configs/local/ignore_frames.yaml, e.g. 5-29/ch_suture_3 frames 170-360).

The ignore file (src/curved_needle_tracking/frame_ignore.py) has manual entries (no `auto`
key), never changed, and auto entries with a `reason`. This script regenerates the
"kp_piece_removed" ones on every run (--no-update-ignore to skip) and keeps other reasons
(e.g. "centerline_past_kp" from sample_centerline_points.py). Only manual entries decide
`ignore_range` here: auto entries are outcomes of this or later steps, so using them as
inputs would make reruns depend on earlier runs.

Frames come from one of
  * the kp_in_mask report (default): its included frames, i.e. every visible keypoint's
    rounded pixel is a mask pixel (inside or on the border). Keypoints are read from
    <data_root>/<seq>/keypoints.json.
  * --kp-csv (per_keypoint.csv of check_kp_on_centerline.py) + --splits (the split JSONs it
    was run on): frames whose visible keypoints all have in_mask = True.
Either way the keypoints are checked again on the RAW mask (no closing): a visible keypoint
whose pixel is not a mask pixel gets status "kp_outside_mask" (with --kp-tol > 0 it is
assigned to a piece within that many px instead).

Pieces are 8-connected components of the raw mask (mask > 0). Keep order: pieces holding a
keypoint (largest first), then the others by area.

    # default source: the strict in-mask frames
    python scripts/select_mask_pieces.py --out outputs/mask_pieces

    # frames from check_kp_on_centerline.py instead
    python scripts/select_mask_pieces.py \
        --kp-csv outputs/kp_on_centerline/per_keypoint.csv \
        --splits splits/raw/train.json splits/raw/val.json --out outputs/mask_pieces_cl

Writes
  <out>/pieces.csv     one row per frame (columns below)
  <out>/summary.json   settings and totals (per session / video too)
  <out>/eligible_frames.json   the eligible frames: paths, visible keypoints, kept pieces,
                       plus the criteria and how many frames each one excluded
  <out>/overlays/      zoomed review crops of frames where something was dropped
                       (green: kept, red: dropped, yellow / cyan ring: tail / tip)
  <write-masks>/<seq>/frame_<frame>_needle_mask.png   filtered masks (only with --write-masks)

pieces.csv columns
  seq, frame, mask_path, status    ok | empty | mask_unreadable | kp_outside_mask | kp_piece_removed
  eligible, ineligible_reason      "|"-joined: the status if not ok, and/or "ignore_range"
  n_pieces, n_kept, n_dropped
  mask_area_px, kept_area_px, dropped_area_px, kept_area_frac, largest_dropped_px
  tip_piece, tail_piece            rank (1, 2, 3) of the kept piece holding the keypoint,
                                   "outside", "removed" (piece < --min-kp-piece-area), or
                                   empty when the keypoint is not visible
  removed_kp_pieces                e.g. "tip:23|tail:41": keypoint pieces removed, with area
  kp_priority_used                 True if the kept set differs from simply the largest pieces
  keep_seeds                       "x,y;x,y": one pixel inside each kept piece. To rebuild the
                                   filtered mask: label the raw mask (8-connected) and keep
                                   the components under these pixels (see keep_pieces()).
  piece{1,2,3}_area_px, piece{1,2,3}_bbox ("x,y,w,h"), piece{1,2,3}_kps ("tip|tail")
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from check_kp_in_mask import KPS, find_frame, is_occluded, mask_path
from curved_needle_tracking import frame_ignore

TAIL_C, TIP_C = (0, 255, 255), (255, 255, 0)


# ---- reusable: apply a selection ------------------------------------------------------
def keep_pieces(mask: np.ndarray, seeds: str) -> np.ndarray:
    """Raw mask + keep_seeds string from pieces.csv -> bool mask with only the kept pieces."""
    m = (mask > 0).astype(np.uint8)
    _, lab = cv2.connectedComponents(m, connectivity=8)
    ids = [lab[int(y), int(x)] for x, y in (s.split(",") for s in seeds.split(";") if s)]
    return np.isin(lab, [i for i in ids if i > 0])


# ---- frame sources -----------------------------------------------------------------------
def frames_from_report(report_path: Path, data_root: Path | None) -> list[list[dict]]:
    report = json.loads(report_path.read_text())
    root = data_root or Path(report["data_root"])
    jobs = []
    for seq, frames in sorted(report["included_frames"].items()):
        if not frames:
            continue
        anns = json.loads((root / seq / "keypoints.json").read_text()).get("frames", {})
        items = []
        for f in frames:
            ann = anns.get(f, {})
            kps = {}
            for kp in KPS:
                xy = ann.get(f"needle_{kp}")
                kps[kp] = xy if xy is not None and not is_occluded(ann.get("occluded"), kp) else None
            fp = find_frame(root / seq, f)
            items.append({"seq": seq, "frame": f, "mask_path": str(mask_path(root / seq, f)),
                          "frame_path": str(fp) if fp else None, "kps": kps})
        jobs.append(items)
    return jobs


def frames_from_kp_csv(csv_path: Path, split_jsons: list[Path], remap: dict[str, str]) -> list[list[dict]]:
    from curved_needle_tracking.dataset import keypoint_validity, load_annotations

    ok: dict[tuple[str, str], bool] = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            key = (row["video_name"], row["frame_id"])
            ok[key] = ok.get(key, True) and row["in_mask"] == "True"
    by_video, seen = defaultdict(list), set()
    for js in split_jsons:
        for ann in load_annotations(js, remap):
            key = (ann["video_name"], ann["frame_id"])
            if not ok.get(key, False) or key in seen or ann.get("type", "original") != "original":
                continue
            seen.add(key)
            tail_v, tip_v = keypoint_validity(ann)
            by_video[ann["video_name"]].append({
                "seq": ann["video_name"], "frame": ann["frame_id"], "mask_path": ann["mask_path"],
                "frame_path": ann.get("frame_path"),
                "kps": {"tail": ann["tail_coords"] if tail_v else None,
                        "tip": ann["tip_coords"] if tip_v else None}})
    missing = sum(v for v in ok.values()) - len(seen)
    if missing:
        print(f"warning: {missing} passing frames of {csv_path.name} are not in the split JSONs")
    return [by_video[v] for v in sorted(by_video)]


# ---- selection -----------------------------------------------------------------------------
def kp_piece(lab: np.ndarray, xy, tol: float) -> int:
    """Label of the piece holding keypoint xy (0 if none within tol px)."""
    H, W = lab.shape
    x, y = int(round(xy[0])), int(round(xy[1]))
    if 0 <= x < W and 0 <= y < H and lab[y, x] > 0:
        return int(lab[y, x])
    if tol <= 0:
        return 0
    r = int(np.ceil(tol))
    y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, H), max(x - r, 0), min(x + r + 1, W)
    win = lab[y0:y1, x0:x1]
    ys, xs = np.nonzero(win)
    if not len(xs):
        return 0
    d = np.hypot(xs + x0 - xy[0], ys + y0 - xy[1])
    j = int(np.argmin(d))
    return int(win[ys[j], xs[j]]) if d[j] <= tol else 0


def pick(order: list[int], area: dict, holders: dict, args) -> list[int]:
    """First args.max_keep of order; past rank args.always_keep only big or keypoint pieces."""
    return [i for r, i in enumerate(order[:args.max_keep])
            if r < args.always_keep or i in holders or area[i] >= args.extra_min_area]


def select(mask: np.ndarray, kps: dict, args) -> dict:
    m = (mask > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    area = {i: int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)}
    out = {"n_pieces": n - 1, "mask_area_px": int(m.sum())}
    if n == 1:
        return {**out, "status": "empty", "keep": [], "lab": lab, "kp_of": {}}

    kp_of, holders = {}, defaultdict(list)          # keypoint -> label, label -> keypoints
    for kp in KPS:
        if kps[kp] is None:
            continue
        i = kp_piece(lab, kps[kp], args.kp_tol)
        kp_of[kp] = i
        if i:
            holders[i].append(kp)
    # tiny pieces around a keypoint are removed outright (not kept, not a candidate)
    small = {i for i in holders if area[i] < args.min_kp_piece_area}
    removed_kp = "|".join(f"{kp}:{area[i]}" for i in sorted(small) for kp in holders[i])
    holders = {i: v for i, v in holders.items() if i not in small}
    cands = [i for i in area if i not in small]
    order = sorted(cands, key=lambda i: (i not in holders, -area[i]))
    keep = pick(order, area, holders, args)
    plain = pick(sorted(cands, key=lambda i: -area[i]), area, {}, args)
    dropped = [i for i in area if i not in keep]

    status = "ok"
    if small:
        status = "kp_piece_removed"
    elif any(i == 0 for i in kp_of.values()):
        status = "kp_outside_mask"

    def seed(i):
        hk = [kps[kp] for kp in holders.get(i, [])]
        if hk and lab[int(round(hk[0][1])), int(round(hk[0][0]))] == i:
            return int(round(hk[0][0])), int(round(hk[0][1]))
        x, y, w, h = stats[i, :4]
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        return int(xs[0] + x), int(ys[0] + y)

    rank = {i: r + 1 for r, i in enumerate(keep)}
    out.update(
        status=status, keep=keep, lab=lab, kp_of=kp_of,
        n_kept=len(keep), n_dropped=len(dropped),
        kept_area_px=sum(area[i] for i in keep),
        dropped_area_px=sum(area[i] for i in dropped),
        largest_dropped_px=max((area[i] for i in dropped), default=0),
        kp_priority_used=set(keep) != set(plain),
        removed_kp_pieces=removed_kp,
        keep_seeds=";".join(f"{x},{y}" for x, y in map(seed, keep)),
    )
    out["kept_area_frac"] = round(out["kept_area_px"] / max(out["mask_area_px"], 1), 4)
    for kp in KPS:
        if kp in kp_of:
            out[f"{kp}_piece"] = ("removed" if kp_of[kp] in small else
                                  rank.get(kp_of[kp], "outside") if kp_of[kp] else "outside")
    for r, i in enumerate(keep[:3], 1):
        x, y, w, h = (int(v) for v in stats[i, :4])
        out[f"piece{r}_area_px"] = area[i]
        out[f"piece{r}_bbox"] = f"{x},{y},{w},{h}"
        out[f"piece{r}_kps"] = "|".join(holders.get(i, []))
    return out


# ---- per sequence -----------------------------------------------------------------------------
FIELDS = ["seq", "frame", "mask_path", "status", "eligible", "ineligible_reason", "removed_kp_pieces", "n_pieces", "n_kept", "n_dropped", "mask_area_px",
          "kept_area_px", "dropped_area_px", "kept_area_frac", "largest_dropped_px", "tip_piece",
          "tail_piece", "kp_priority_used", "keep_seeds", "piece1_area_px", "piece1_bbox", "piece1_kps",
          "piece2_area_px", "piece2_bbox", "piece2_kps", "piece3_area_px", "piece3_bbox", "piece3_kps"]


def process(job: tuple) -> list[dict]:
    items, args = job
    rows = []
    for it in items:
        row = {"seq": it["seq"], "frame": it["frame"], "mask_path": it["mask_path"]}
        mask = cv2.imread(it["mask_path"], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            rows.append({**row, "status": "mask_unreadable"})
            continue
        sel = select(mask, it["kps"], args)
        if args.write_masks and sel["keep"]:
            p = args.write_masks / it["seq"] / f"frame_{it['frame']}_needle_mask.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), np.isin(sel["lab"], sel["keep"]).astype(np.uint8) * 255)
        rows.append({**row, **{k: v for k, v in sel.items() if k in FIELDS}})
    return rows


# ---- review crops ------------------------------------------------------------------------------
def draw(it: dict, args, size: int = 480) -> np.ndarray | None:
    img = cv2.imread(it["frame_path"]) if it.get("frame_path") else None
    mask = cv2.imread(it["mask_path"], cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        return None
    sel = select(mask, it["kps"], args)
    lab = sel["lab"]
    kept = np.isin(lab, sel["keep"])
    dropped = (lab > 0) & ~kept
    over = img.copy()
    over[kept] = (0, 200, 0)
    over[dropped] = (0, 0, 255)
    img = cv2.addWeighted(over, 0.45, img, 0.55, 0)
    ys, xs = np.nonzero(lab > 0)
    pts = [np.stack([xs, ys], 1)] + [np.array([it["kps"][kp]]) for kp in KPS if it["kps"][kp] is not None]
    P = np.vstack(pts)
    x0, y0 = np.maximum(P.min(0) - 30, 0)
    x1, y1 = np.minimum(P.max(0) + 30, [img.shape[1] - 1, img.shape[0] - 1])
    for kp, col in (("tail", TAIL_C), ("tip", TIP_C)):
        if it["kps"][kp] is not None:
            cv2.circle(img, (int(round(it["kps"][kp][0])), int(round(it["kps"][kp][1]))),
                       max(4, int(0.006 * max(x1 - x0, y1 - y0))), col, 2, cv2.LINE_AA)
    crop = img[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
    sc = size / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    txt = (f"{it['seq'].split('/')[-1]} {it['frame']}  pieces={sel['n_pieces']} "
           f"dropped={sel.get('n_dropped', 0)} ({sel.get('dropped_area_px', 0)} px)"
           + ("  KP-PRIORITY" if sel.get("kp_priority_used") else "")
           + (f"  REMOVED {sel['removed_kp_pieces']}" if sel.get("removed_kp_pieces") else ""))
    canvas = np.zeros((crop.shape[0] + 28, max(crop.shape[1], 480), 3), np.uint8)
    canvas[28:, :crop.shape[1]] = crop
    cv2.putText(canvas, txt, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


# ---- main ----------------------------------------------------------------------------------------
def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("status") in ("ok", "kp_outside_mask", "kp_piece_removed")]
    pct = lambda x: {f"p{q}": int(np.percentile(x, q)) for q in (50, 90, 99)} if len(x) else {}
    dropped_px = [r["dropped_area_px"] for r in ok if r["n_dropped"]]
    return {
        "n_frames": len(rows),
        "status": dict(Counter(r.get("status") for r in rows)),
        "n_pieces": dict(sorted(Counter(min(r["n_pieces"], 5) for r in ok).items())),
        "frames_with_dropped_pieces": sum(r["n_dropped"] > 0 for r in ok),
        "frames_kp_priority_used": sum(bool(r["kp_priority_used"]) for r in ok),
        "dropped_area_px_when_dropping": pct(dropped_px),
        "kept_area_frac_min": min((r["kept_area_frac"] for r in ok), default=None),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", type=Path, default=Path("outputs/kp_in_mask/kp_in_mask_report.json"),
                   help="kp_in_mask_report.json (default source)")
    p.add_argument("--data-root", type=Path, default=None, help="override the report's data_root")
    p.add_argument("--kp-csv", type=Path, default=None,
                   help="per_keypoint.csv of check_kp_on_centerline.py (use instead of --report)")
    p.add_argument("--splits", type=Path, nargs="*", default=[Path("splits/raw/train.json"), Path("splits/raw/val.json")],
                   help="split JSONs the --kp-csv was computed from (frame / mask paths, keypoints)")
    p.add_argument("--path-remap", nargs="*", default=[], metavar="OLD=NEW",
                   help="path prefix rewrites for the split JSONs, e.g. /cranberry/maix1/needle=/mnt/needle")
    p.add_argument("--max-keep", type=int, default=3, help="keep at most this many pieces per mask")
    p.add_argument("--always-keep", type=int, default=2,
                   help="the first this many pieces are kept whatever their size")
    p.add_argument("--extra-min-area", type=int, default=100,
                   help="pieces past --always-keep need at least this area (px), unless they hold a keypoint")
    p.add_argument("--min-kp-piece-area", type=int, default=50,
                   help="remove pieces holding the tip / tail that are smaller than this (px)")
    p.add_argument("--ignore-config", type=Path, default=Path("configs/local/ignore_frames.yaml"),
                   help="YAML of frame ranges to leave out of the dataset")
    p.add_argument("--no-update-ignore", action="store_true",
                   help="do not write the kp_piece_removed frames into --ignore-config")
    p.add_argument("--kp-tol", type=float, default=0.0,
                   help="a keypoint not on a mask pixel joins the nearest piece within this many px (0 = off)")
    p.add_argument("--out", type=Path, default=Path("outputs/mask_pieces"))
    p.add_argument("--write-masks", type=Path, default=None, help="also write the filtered masks here")
    p.add_argument("--n-overlays", type=int, default=40, help="review crops (half where keypoint priority mattered)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.kp_csv:
        remap = dict(s.split("=", 1) for s in args.path_remap)
        jobs = frames_from_kp_csv(args.kp_csv, args.splits, remap)
        source = {"kp_csv": str(args.kp_csv), "splits": [str(s) for s in args.splits]}
    else:
        jobs = frames_from_report(args.report, args.data_root)
        source = {"report": str(args.report)}
    items = [it for job in jobs for it in job]
    print(f"{len(items)} frames in {len(jobs)} sequences")

    with Pool(args.workers) as pool:
        rows = [r for rs in tqdm(pool.imap_unordered(process, [(j, args) for j in jobs]), total=len(jobs))
                for r in rs]
    rows.sort(key=lambda r: (r["seq"], r["frame"]))

    # manual entries only: auto entries come from this script or from later steps
    ranges = frame_ignore.to_ranges_dict(frame_ignore.load_entries(args.ignore_config), manual_only=True)
    for r in rows:
        why = [r["status"]] if r.get("status") != "ok" else []
        if frame_ignore.is_ignored(r["seq"], r["frame"], ranges):
            why.append("ignore_range")
        r["eligible"] = not why
        r["ineligible_reason"] = "|".join(why)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "pieces.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    group = lambda r: r["seq"].split("/")[0] if "/" in r["seq"] else r["seq"]
    groups = defaultdict(list)
    for r in rows:
        groups[group(r)].append(r)
    summary = {"settings": {**source, **vars(args)},
               "summary": summarize(rows), "per_group": {g: summarize(rs) for g, rs in sorted(groups.items())}}
    # default=str: Paths (also inside lists such as --splits) and numpy scalars
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # eligible frames -> JSON index for the dataset
    by_key = {(it["seq"], it["frame"]): it for it in items}
    eligible = []
    for r in rows:
        if not r["eligible"]:
            continue
        it = by_key[(r["seq"], r["frame"])]
        e = {"seq": r["seq"], "frame": r["frame"], "frame_path": it.get("frame_path"),
             "mask_path": r["mask_path"]}
        if args.write_masks:
            e["filtered_mask_path"] = str(args.write_masks / r["seq"] / f"frame_{r['frame']}_needle_mask.png")
        e.update(tip=it["kps"]["tip"], tail=it["kps"]["tail"],       # null = not visible
                 tip_piece=r.get("tip_piece"), tail_piece=r.get("tail_piece"),
                 n_kept=r["n_kept"], keep_seeds=r["keep_seeds"])
        eligible.append(e)
    index = {
        "criteria": {
            "source": source,
            "keypoints": "every visible tip / tail on a kept mask piece (raw mask, border included)",
            "min_kp_piece_area_px": args.min_kp_piece_area,
            "pieces": f"at most {args.max_keep} kept; past the first {args.always_keep} only if "
                      f">= {args.extra_min_area} px or holding a keypoint",
            "ignore_ranges": {s: [list(x) for x in v] for s, v in ranges.items()},
        },
        "n_candidates": len(rows),
        "n_eligible": len(eligible),
        "excluded_by_reason": dict(Counter(x for r in rows for x in r["ineligible_reason"].split("|") if x)),
        "frames": eligible,
    }
    (args.out / "eligible_frames.json").write_text(json.dumps(index, indent=1, default=str))

    if not args.no_update_ignore:
        auto = defaultdict(list)
        for r in rows:
            if r.get("status") == "kp_piece_removed":
                auto[r["seq"]].append(int(r["frame"]))
        c = frame_ignore.update_auto(args.ignore_config, "kp_piece_removed", auto)
        print(f"{args.ignore_config}: {c['manual']} manual entries kept, {c['entries']} kp_piece_removed "
              f"entries ({c['frames']} frames); other auto reasons kept")

    # review crops: removed keypoint pieces, keypoint priority mattered, then other drops
    rng = random.Random(args.seed)
    removed = [r for r in rows if r.get("status") == "kp_piece_removed"]
    prio = [r for r in rows if r.get("kp_priority_used") and r.get("status") != "kp_piece_removed"]
    other = [r for r in rows if r.get("n_dropped") and not r.get("kp_priority_used")
             and r.get("status") != "kp_piece_removed"]
    picks = rng.sample(removed, min(args.n_overlays // 3, len(removed)))
    picks += rng.sample(prio, min(args.n_overlays // 3, len(prio)))
    picks += rng.sample(other, min(args.n_overlays - len(picks), len(other)))
    for r in tqdm(picks, desc="overlays"):
        im = draw(by_key[(r["seq"], r["frame"])], args)
        if im is not None:
            name = f"{r['seq'].replace('/', '__').replace(' ', '_')}__{r['frame']}.jpg"
            (args.out / "overlays").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.out / "overlays" / name), im)

    print(json.dumps(summary["summary"], indent=1, default=str))
    print(f"eligible: {index['n_eligible']} / {index['n_candidates']} frames, "
          f"excluded by reason: {index['excluded_by_reason']} -> {args.out / 'eligible_frames.json'}")
    print(f"wrote {args.out / 'pieces.csv'}, {args.out / 'summary.json'}, {len(picks)} overlays"
          + (f", masks to {args.write_masks}" if args.write_masks else ""))


if __name__ == "__main__":
    main()
