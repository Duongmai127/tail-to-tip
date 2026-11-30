"""
Centerline points for the eligible frames (eligible_frames.json from select_mask_pieces.py):
thin the needle mask, keep the main trunk, order it tail -> tip, and sample between
--min-points and --max-points points along it. Frames whose centerline runs past a visible
tip or tail (thread or a stray stroke in the mask beyond the keypoint, a corner branch)
are added to configs/local/ignore_frames.yaml as "centerline_past_kp".

Per frame:
  1. mask = the filtered mask (at most 3 kept pieces) of select_mask_pieces.py; if it was not
     written (--write-masks), the raw mask restricted to the pieces under keep_seeds.
  2. fill holes, thin (Zhang-Suen), keep the longest path through each piece's skeleton
     (drops side branches), smooth it.
  3. chain the pieces end to end (longest first, nearest free end), then orient the chain so
     the visible tail is nearest its start and the visible tip nearest its end. Gaps between
     pieces count as their chord.
  4. project each visible keypoint onto the chain. Overshoot = centerline length beyond it:
     from the chain start to the tail, from the tip to the chain end (including whole pieces
     beyond the keypoint). Overshoot > --over-k * r + --over-px (r = median half-width of
     the mask along the centerline) -> "centerline_past_tail" / "centerline_past_tip": the frame is
     ignored. Keypoints annotated on the medial-axis end give overshoot ~0; a corner branch
     of a blunt end adds up to ~1.4 r, hence the r term.
  5. cut the chain at the keypoint projections and put the keypoints themselves at its ends,
     so points[0] = tail and points[-1] = tip when visible (else the skeleton end).
  6. n = clip(round(visible length / --spacing) + 1, --min-points, --max-points) points,
     evenly spaced by arc length over the pieces, never in a gap; the first and last points
     are the chain ends.

    python scripts/sample_centerline_points.py \
        --eligible outputs/mask_pieces/eligible_frames.json --out outputs/centerline_points

Writes
  <out>/centerline_points.json  per frame: points (tail -> tip), piece index of each point,
                     length, orientation, overshoots, ignore + reasons; frames with
                     ignore = false are the training set
  <out>/per_frame.csv           the scalars of the JSON
  <out>/overlays/<category>/    zoomed crops: green mask outline, grey full skeleton trunk,
                     points red (tail) -> blue (tip), yellow / cyan ring = tail / tip
  configs/local/ignore_frames.yaml    "centerline_past_kp" entries regenerated (--no-update-ignore
                     to skip); manual entries and other reasons are kept
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from curved_needle_tracking import frame_ignore
from select_mask_pieces import keep_pieces
from curved_needle_tracking.skeleton import THINNING, longest_paths, skeletonize, smooth
from curved_needle_tracking.skeleton import chain as chain_pieces

KPS = ("tail", "tip")
REASON = "centerline_past_kp"
TAIL_C, TIP_C = (0, 255, 255), (255, 255, 0)


# ---- geometry ---------------------------------------------------------------------------
def arclen(p: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def point_at(p: np.ndarray, s: np.ndarray, t: float) -> np.ndarray:
    return np.array([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])


def fill_holes(m: np.ndarray) -> np.ndarray:
    pad = cv2.copyMakeBorder(m.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    outside = pad.copy()
    cv2.floodFill(outside, None, (0, 0), 1)
    return ((pad | (1 - outside)) > 0)[1:-1, 1:-1]


class Chain:
    """Ordered polyline pieces with one arc-length parameter s across them (gaps = chords)."""

    def __init__(self, pieces: list[np.ndarray]):
        self.pieces, self.s0, self.lens = pieces, [], []
        s = 0.0
        for k, p in enumerate(pieces):
            if k:
                s += float(np.linalg.norm(p[0] - pieces[k - 1][-1]))
            self.s0.append(s)
            self.lens.append(arclen(p))
            s += self.lens[-1][-1]
        self.total = s

    def project(self, q: np.ndarray) -> tuple[float, float, np.ndarray]:
        """Nearest point on the pieces -> (s along the chain, distance, the point)."""
        best = (np.inf, 0.0, q)
        for p, l, s0 in zip(self.pieces, self.lens, self.s0):
            if len(p) == 1:
                d = float(np.linalg.norm(p[0] - q))
                if d < best[0]:
                    best = (d, s0, p[0])
                continue
            a, v = p[:-1], np.diff(p, axis=0)
            vv = np.maximum((v ** 2).sum(1), 1e-12)
            u = np.clip(((q - a) * v).sum(1) / vv, 0.0, 1.0)
            c = a + u[:, None] * v
            d = np.linalg.norm(c - q, axis=1)
            j = int(np.argmin(d))
            if d[j] < best[0]:
                best = (float(d[j]), s0 + l[j] + u[j] * np.sqrt(vv[j]), c[j])
        return best[1], best[0], best[2]

    def cut(self, a: float, b: float) -> list[np.ndarray]:
        """Pieces restricted to chain parameter [a, b]; pieces outside or cut to < 0.5 px dropped."""
        out = []
        for p, l, s0 in zip(self.pieces, self.lens, self.s0):
            lo, hi = a - s0, b - s0
            if hi < 0 or lo > l[-1]:
                continue
            lo, hi = max(lo, 0.0), min(hi, l[-1])
            if len(p) == 1:
                out.append(p.copy())
            elif hi - lo >= 0.5:
                out.append(np.vstack([point_at(p, l, lo), p[(l > lo) & (l < hi)], point_at(p, l, hi)]))
        return out


def sample(pieces: list[np.ndarray], n: int) -> tuple[np.ndarray, list[int]]:
    """n points evenly spaced by arc length over the pieces (never in a gap), ends included."""
    lens = [arclen(p) for p in pieces]
    bounds = np.cumsum([0.0] + [l[-1] for l in lens])           # piece starts on the joint scale
    s = np.linspace(0.0, bounds[-1], n)
    k = np.clip(np.searchsorted(bounds, s, side="right") - 1, 0, len(pieces) - 1)
    pts = [point_at(pieces[j], lens[j], t - bounds[j]) if len(pieces[j]) > 1 else pieces[j][0]
           for j, t in zip(k, s)]
    return np.asarray(pts), k.tolist()


# ---- one frame ----------------------------------------------------------------------------
def load_mask(e: dict) -> np.ndarray | None:
    fp = e.get("filtered_mask_path")
    if fp and Path(fp).exists():
        m = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        return None if m is None else m > 0
    raw = cv2.imread(e["mask_path"], cv2.IMREAD_GRAYSCALE)
    return None if raw is None else keep_pieces(raw, e["keep_seeds"])


def trunk(mask: np.ndarray, smooth_px: int) -> tuple[list[np.ndarray], np.ndarray]:
    """-> centerline pieces (longest skeleton path per piece, smoothed), distance transform."""
    m = fill_holes(mask)
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    skel = skeletonize(m, THINNING["zhangsuen"])
    paths = longest_paths(skel, lab, list(range(1, n)))
    return [smooth(p, smooth_px) for p in paths.values() if len(p) >= 1], dt


def process_frame(e: dict, args) -> dict:
    rec = {"seq": e["seq"], "frame": e["frame"], "tail": e.get("tail"), "tip": e.get("tip"),
           "reasons": []}
    mask = load_mask(e)
    if mask is None or not mask.any():
        return {**rec, "reasons": ["no_mask"]}
    pieces, dt = trunk(mask, args.smooth_px)
    pieces = [p for p in pieces if len(p) >= 2] or pieces
    if not pieces:
        return {**rec, "reasons": ["no_centerline"]}

    chain = chain_pieces([p.copy() for p in pieces])
    vis = {kp: np.asarray(e[kp], float) for kp in KPS if e.get(kp) is not None}
    a, b = chain[0][0], chain[-1][-1]
    keep = sum(np.linalg.norm(vis[kp] - (a if kp == "tail" else b)) for kp in vis)
    flip = sum(np.linalg.norm(vis[kp] - (b if kp == "tail" else a)) for kp in vis)
    if flip < keep:
        chain = [p[::-1] for p in reversed(chain)]
    C = Chain(chain)
    allp = np.round(np.vstack(chain)).astype(int)
    allp = allp[(allp[:, 0] >= 0) & (allp[:, 0] < dt.shape[1]) & (allp[:, 1] >= 0) & (allp[:, 1] < dt.shape[0])]
    r = max(float(np.median(dt[allp[:, 1], allp[:, 0]])) if len(allp) else 1.0, 1.0)  # half-width
    rec.update(half_width_px=round(r, 2), oriented=bool(vis), n_pieces=len(chain), skeleton_len_px=round(C.total, 2),
               full_trunk=[np.round(p, 1).tolist() for p in chain])

    # overshoot past the visible keypoints
    s_cut = {"tail": 0.0, "tip": C.total}
    for kp, q in vis.items():
        s, d, _ = C.project(q)
        over = s if kp == "tail" else C.total - s
        tol = args.over_k * r + args.over_px
        rec[f"{kp}_overshoot_px"] = round(float(over), 2)
        rec[f"{kp}_tol_px"] = round(tol, 2)
        rec[f"{kp}_dist_to_centerline_px"] = round(d, 2)
        s_cut[kp] = s
        if over > tol:
            rec["reasons"].append(f"centerline_past_{kp}")
    if s_cut["tail"] > s_cut["tip"]:
        rec["reasons"].append("kp_order_inconsistent")
        return rec

    # cut at the keypoints, put the keypoints at the ends, sample
    cut = C.cut(s_cut["tail"], s_cut["tip"])
    if not cut:
        rec["reasons"].append("no_centerline")
        return rec
    if "tail" in vis:
        cut[0] = np.vstack([vis["tail"], cut[0][1:]]) if len(cut[0]) > 1 else vis["tail"][None]
    if "tip" in vis:
        cut[-1] = np.vstack([cut[-1][:-1], vis["tip"]]) if len(cut[-1]) > 1 else vis["tip"][None]
    length = sum(arclen(p)[-1] for p in cut)
    n = int(np.clip(round(length / args.spacing) + 1, args.min_points, args.max_points))
    pts, idx = sample(cut, n)
    rec.update(points=np.round(pts, 2).tolist(), piece_index=idx, n_points=len(pts),
               length_px=round(float(length), 2))
    return rec


def process(job: tuple) -> list[dict]:
    frames, args = job
    return [process_frame(e, args) for e in frames]


# ---- review crops ---------------------------------------------------------------------------
def draw(e: dict, rec: dict, size: int = 420) -> np.ndarray | None:
    img = cv2.imread(e["frame_path"]) if e.get("frame_path") else None
    mask = load_mask(e)
    if img is None or mask is None or not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    P = [np.stack([xs, ys], 1)] + [np.asarray([e[kp]], float) for kp in KPS if e.get(kp) is not None]
    P = np.vstack(P)
    x0, y0 = np.maximum(P.min(0) - 25, 0).astype(int)
    x1, y1 = np.minimum(P.max(0) + 25, [img.shape[1] - 1, img.shape[0] - 1]).astype(int)
    sc = size / max(x1 - x0 + 1, y1 - y0 + 1)
    crop = cv2.resize(img[y0:y1 + 1, x0:x1 + 1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    T = lambda p: (int(round((p[0] - x0 + 0.5) * sc - 0.5)), int(round((p[1] - y0 + 0.5) * sc - 0.5)))
    mc = cv2.resize(mask[y0:y1 + 1, x0:x1 + 1].astype(np.uint8), crop.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(mc, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(crop, cnts, -1, (0, 200, 0), 1)
    for p in rec.get("full_trunk", []):
        p = np.asarray(p)
        for a in range(len(p) - 1):
            cv2.line(crop, T(p[a]), T(p[a + 1]), (170, 170, 170), 1, cv2.LINE_AA)
    pts = np.asarray(rec.get("points", []))
    for k, q in enumerate(pts):
        t = k / max(len(pts) - 1, 1)
        cv2.circle(crop, T(q), 4, (int(255 * t), 0, int(255 * (1 - t))), -1, cv2.LINE_AA)
    for kp, col in (("tail", TAIL_C), ("tip", TIP_C)):
        if e.get(kp) is not None:
            cv2.circle(crop, T(e[kp]), 9, col, 2, cv2.LINE_AA)
    txt = f"{e['seq'].split('/')[-1][:24]} {e['frame']} n={rec.get('n_points', 0)}"
    for kp in KPS:
        if f"{kp}_overshoot_px" in rec:
            txt += f" {kp}:{rec[f'{kp}_overshoot_px']:.0f}/{rec[f'{kp}_tol_px']:.0f}"
    canvas = np.zeros((crop.shape[0] + 44, max(crop.shape[1], size), 3), np.uint8)
    canvas[44:, :crop.shape[1]] = crop
    cv2.putText(canvas, txt, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, ",".join(rec["reasons"]) or "ok", (4, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 0, 255) if rec["reasons"] else (0, 255, 0), 1, cv2.LINE_AA)
    return canvas


# ---- main -------------------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eligible", type=Path, default=Path("outputs/mask_pieces/eligible_frames.json"))
    p.add_argument("--out", type=Path, default=Path("outputs/centerline_points"))
    p.add_argument("--min-points", type=int, default=2)
    p.add_argument("--max-points", type=int, default=20)
    p.add_argument("--spacing", type=float, default=12.0,
                   help="target spacing (px) between points; the count is then clipped to [min, max]")
    p.add_argument("--smooth-px", type=int, default=3, help="box smoothing half-window along the skeleton")
    p.add_argument("--over-k", type=float, default=1.5, help="overshoot tolerance = over_k * r + over_px")
    p.add_argument("--over-px", type=float, default=2.0)
    p.add_argument("--ignore-config", type=Path, default=Path("configs/local/ignore_frames.yaml"))
    p.add_argument("--no-update-ignore", action="store_true",
                   help="do not write the centerline_past_kp frames into --ignore-config")
    p.add_argument("--n-overlays", type=int, default=16, help="crops per category")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    elig = json.loads(args.eligible.read_text())
    frames = elig["frames"]
    by_seq = defaultdict(list)
    for e in frames:
        by_seq[e["seq"]].append(e)
    print(f"{len(frames)} eligible frames in {len(by_seq)} sequences")

    with Pool(args.workers) as pool:
        recs = [r for rs in tqdm(pool.imap_unordered(process, [(v, args) for v in by_seq.values()]),
                                 total=len(by_seq)) for r in rs]
    recs.sort(key=lambda r: (r["seq"], r["frame"]))

    # manual ranges edited after select_mask_pieces.py ran still count
    manual = frame_ignore.to_ranges_dict(frame_ignore.load_entries(args.ignore_config), manual_only=True)
    for r in recs:
        if frame_ignore.is_ignored(r["seq"], r["frame"], manual):
            r["reasons"].append("ignore_range")
        r["ignore"] = bool(r["reasons"])

    args.out.mkdir(parents=True, exist_ok=True)
    reasons = Counter(x for r in recs for x in r["reasons"])
    used = [r for r in recs if not r["ignore"]]
    out = {
        "source": str(args.eligible),
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "n_frames": len(recs), "n_used": len(used), "ignored_by_reason": dict(reasons),
        "n_points": dict(sorted(Counter(r.get("n_points", 0) for r in used).items())),
        "frames": [{k: v for k, v in r.items() if k != "full_trunk"} for r in recs],
    }
    (args.out / "centerline_points.json").write_text(json.dumps(out, indent=1))

    cols = ["seq", "frame", "ignore", "reasons", "n_points", "n_pieces", "length_px", "skeleton_len_px",
            "oriented", "half_width_px", "tail_overshoot_px", "tail_tol_px", "tail_dist_to_centerline_px",
            "tip_overshoot_px", "tip_tol_px", "tip_dist_to_centerline_px"]
    with open(args.out / "per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, "reasons": "|".join(r["reasons"])} for r in recs)

    if not args.no_update_ignore:
        past = defaultdict(list)
        for r in recs:
            if any(x.startswith("centerline_past_") for x in r["reasons"]):
                past[r["seq"]].append(int(r["frame"]))
        c = frame_ignore.update_auto(args.ignore_config, REASON, past)
        print(f"{args.ignore_config}: {c['manual']} manual entries kept, {c['entries']} {REASON} entries "
              f"({c['frames']} frames); other auto reasons kept")

    # review crops
    rng = random.Random(args.seed)
    by_key = {(e["seq"], e["frame"]): e for e in frames}
    cats = {"ok_random": [r for r in used],
            "past_tail": [r for r in recs if "centerline_past_tail" in r["reasons"]],
            "past_tip": [r for r in recs if "centerline_past_tip" in r["reasons"]],
            "multi_piece": [r for r in used if r.get("n_pieces", 0) >= 2],
            "other_ignored": [r for r in recs if r["ignore"] and not any(
                x.startswith("centerline_past_") or x == "ignore_range" for x in r["reasons"])]}
    for name, rs in cats.items():
        for r in rng.sample(rs, min(args.n_overlays, len(rs))):
            im = draw(by_key[(r["seq"], r["frame"])], r)
            if im is not None:
                d = args.out / "overlays" / name
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{r['seq'].replace('/', '__').replace(' ', '_')}__{r['frame']}.jpg"), im)

    print(f"used {len(used)} / {len(recs)} frames; ignored by reason: {dict(reasons)}")
    print(f"points per frame (used): {out['n_points']}")
    print(f"wrote {args.out / 'centerline_points.json'}, {args.out / 'per_frame.csv'}, {args.out / 'overlays'}")


if __name__ == "__main__":
    main()
