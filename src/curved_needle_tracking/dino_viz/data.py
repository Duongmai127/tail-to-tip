"""
Frame selection, mask -> patch-grid coverage / labels, query points, and the frames table.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..skeleton import longest_paths, skeletonize
from .config import DinoVizConfig

NEEDLE, BACKGROUND, IGNORE = 1, 0, -1


def video_key(video_name: str) -> str:
    """'2-24 stent with arms/aero_1throw-v3' -> '2-24_stent_with_arms__aero_1throw-v3' (file-name safe)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", video_name.replace("/", "__"))


def _remap(path: str, remap: dict[str, str]) -> str:
    for old, new in remap.items():
        if path.startswith(old):
            return new + path[len(old):]
    return path


def input_size(h: int, w: int, resolution: int, patch: int) -> tuple[int, int]:
    """(H', W') multiples of `patch`, long side ~= resolution, aspect ratio preserved up to rounding."""
    long_px = max(patch, round(resolution / patch) * patch)
    s = long_px / max(h, w)
    return (max(patch, round(h * s / patch) * patch), max(patch, round(w * s / patch) * patch))


def read_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return m > 127


def coverage_grid(mask: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Area-pool a bool mask to (gh, gw): fraction of each patch's area covered by needle."""
    gh, gw = grid
    return cv2.resize(mask.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)


def patch_labels(cov: np.ndarray, thresh: float) -> np.ndarray:
    lab = np.full(cov.shape, IGNORE, np.int8)
    lab[cov >= thresh] = NEEDLE
    lab[cov <= 0] = BACKGROUND
    return lab


# ---- frame table -------------------------------------------------------------------------
def load_entries(cfg: DinoVizConfig) -> list[dict]:
    entries = []
    for p in cfg.splits:
        split = Path(p).stem
        for e in json.load(open(p)):
            e = dict(e)
            e["split"] = split
            e["frame_path"] = _remap(e["frame_path"], cfg.path_remap)
            e["mask_path"] = _remap(e["mask_path"], cfg.path_remap)
            entries.append(e)
    if cfg.videos:
        keep = set(cfg.videos)
        entries = [e for e in entries if e["video_name"] in keep]
        missing = keep - {e["video_name"] for e in entries}
        if missing:
            raise ValueError(f"videos not found in splits: {sorted(missing)}")
    return entries


def _count_needle_patches(e: dict, cfg: DinoVizConfig, patch: int) -> int:
    m = read_mask(e["mask_path"])
    cov = coverage_grid(m, input_size(*m.shape, cfg.resolution, patch))
    return int((cov >= cfg.needle_cov_thresh).sum())


def select_frames(cfg: DinoVizConfig, patch: int = 16, workers: int = 16) -> pd.DataFrame:
    """
    Per video: count needle patches on every annotated frame (at the `patch` grid), then take
    `frames_per_video` evenly spaced frames among those with >= min_needle_patches. Videos with
    too few passing frames fall back to failing frames (still flagged) so every video appears.
    """
    entries = load_entries(cfg)
    with ThreadPoolExecutor(workers) as ex:
        counts = list(ex.map(lambda e: _count_needle_patches(e, cfg, patch), entries))
    by_video = defaultdict(list)
    for e, n in zip(entries, counts):
        e["n_needle_patches_select"] = n
        by_video[e["video_name"]].append(e)

    rows = []
    for vid in sorted(by_video):
        es = sorted(by_video[vid], key=lambda e: e["frame_id"])
        ok = [e for e in es if e["n_needle_patches_select"] >= cfg.min_needle_patches]
        bad = [e for e in es if e["n_needle_patches_select"] < cfg.min_needle_patches]
        chosen = _even(ok, cfg.frames_per_video)
        chosen += _even(bad, cfg.frames_per_video - len(chosen))   # top up only if too few pass
        for e in sorted(chosen, key=lambda e: e["frame_id"]):
            rows.append({
                "video_id": vid, "video_key": video_key(vid), "frame_id": e["frame_id"],
                "split": e["split"], "frame_path": e["frame_path"], "mask_path": e["mask_path"],
                "n_frames_video": len(es), "n_passing_video": len(ok),
                "n_needle_patches_select": e["n_needle_patches_select"],
                "oriented": bool(e.get("oriented", False)),
                "tail_xy": json.dumps(None if e.get("tail_occluded", True) else e.get("tail_coords")),
                "tip_xy": json.dumps(None if e.get("tip_occluded", True) else e.get("tip_coords")),
                "centerline": json.dumps(e.get("centerline_points")),
            })
    df = pd.DataFrame(rows)
    df["flag_few_needle"] = df["n_needle_patches_select"] < cfg.min_needle_patches
    # which frames get per-frame figures / query figures: evenly spaced subset per video
    df["viz"] = False
    df["query"] = False
    for _, g in df.groupby("video_id"):
        viz = _even(list(g.index), cfg.viz_frames_per_video)
        df.loc[viz, "viz"] = True
        df.loc[_even(viz, cfg.query_frames_per_video), "query"] = True
    return df


def _even(items: list, k: int) -> list:
    """k items evenly spaced over the list (all of them if k >= len)."""
    if k <= 0 or not items:
        return []
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, min(k, len(items)))).astype(int))
    return [items[i] for i in idx]


def frames_table(cfg: DinoVizConfig) -> pd.DataFrame:
    p = cfg.root / "frames.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run the 'select' step first")
    return pd.read_csv(p, dtype={"frame_id": str})


def read_frame_rgb(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


# ---- query points ------------------------------------------------------------------------
def _arc_midpoint(pts: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    half = s[-1] / 2
    i = int(np.clip(np.searchsorted(s, half), 1, len(s) - 1))
    t = (half - s[i - 1]) / max(seg[i - 1], 1e-9)
    return pts[i - 1] + t * (pts[i] - pts[i - 1])


def query_points(row: pd.Series, mask: np.ndarray) -> dict[str, np.ndarray]:
    """
    {'tip', 'middle', 'tail'} (x, y) in frame pixels. Uses the stored centerline (mask skeleton
    chain, ordered tail -> tip) when the frame is oriented; otherwise the longest skeleton path of
    the mask with neutral names 'end A' / 'end B'.
    """
    cl = json.loads(row["centerline"]) if isinstance(row.get("centerline"), str) else None
    if cl and len(cl) >= 2 and bool(row.get("oriented", False)):
        pts = np.asarray(cl, float)
        return {"tip": pts[-1], "middle": _arc_midpoint(pts), "tail": pts[0]}
    skel = skeletonize(mask)
    n, lab = cv2.connectedComponents(mask.astype(np.uint8))
    paths = longest_paths(skel, lab, range(1, n))
    if not paths:
        ys, xs = np.nonzero(mask)
        c = np.array([xs.mean(), ys.mean()]) if len(xs) else np.array(mask.shape[::-1]) / 2
        return {"middle": c}
    pts = max(paths.values(), key=lambda p: np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    return {"end A": pts[0], "middle": _arc_midpoint(pts), "end B": pts[-1]}


def point_to_patch(xy: np.ndarray, frame_hw: tuple[int, int], grid: tuple[int, int],
                   cov: np.ndarray, thresh: float) -> int:
    """Flat index of the patch under xy, moved to the nearest needle patch (coverage >= thresh)
    or, failing that, the highest-coverage patch in the 3x3 neighbourhood."""
    gh, gw = grid
    h, w = frame_hw
    r = int(np.clip(xy[1] / h * gh, 0, gh - 1))
    c = int(np.clip(xy[0] / w * gw, 0, gw - 1))
    rr, cc = np.nonzero(cov >= thresh)
    if len(rr):
        d = (rr - r) ** 2 + (cc - c) ** 2
        j = int(np.argmin(d))
        if d[j] <= 4:
            return int(rr[j] * gw + cc[j])
    r0, r1, c0, c1 = max(r - 1, 0), min(r + 2, gh), max(c - 1, 0), min(c + 2, gw)
    sub = cov[r0:r1, c0:c1]
    i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return int((r0 + i) * gw + c0 + j)
