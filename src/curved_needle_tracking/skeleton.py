"""
Mask -> centerline helpers used by scripts/sample_centerline_points.py: thinning, the longest
path through each piece's skeleton, smoothing, and chaining pieces end to end. Also the
polyline helpers shared with the dataset (arc length, resampling, clipping to the image).

longest_paths / smooth / chain were adapted from BackboneExtractor in the
needle-segmentation-keypoint-tracking repository (keypoint_tracking/needle_extractor.py).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

THINNING = {"zhangsuen": cv2.ximgproc.THINNING_ZHANGSUEN, "guohall": cv2.ximgproc.THINNING_GUOHALL}


def skeletonize(mask: np.ndarray, thinning_type: int = THINNING["zhangsuen"]) -> np.ndarray:
    """Bool mask -> bool 1-px skeleton (opencv-contrib thinning)."""
    return cv2.ximgproc.thinning(mask.astype(np.uint8) * 255, thinningType=thinning_type) > 0


def longest_paths(skel: np.ndarray, labels: np.ndarray, comps) -> dict:
    """
    Component label -> (K, 2) x/y pixels of the longest path through its skeleton (drops
    spurs). All components share one graph, so the two Dijkstra sweeps (farthest pixel from
    any start, then farthest from that) are one call each.
    """
    ys, xs = np.nonzero(skel)
    n = len(xs)
    index = np.full(skel.shape, -1, np.int64)
    index[ys, xs] = np.arange(n)
    h, w = skel.shape
    rows, cols, wts = [], [], []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):          # each undirected edge once
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < h) & (x2 >= 0) & (x2 < w)
        j = index[y2[ok], x2[ok]]
        hit = j >= 0
        rows.append(np.nonzero(ok)[0][hit])
        cols.append(j[hit])
        wts.append(np.full(hit.sum(), np.hypot(dy, dx)))
    graph = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    comp = labels[ys, xs]
    present = [c for c in comps if (comp == c).any()]
    if not present:
        return {}

    def farthest(dist):
        return [int(np.argmax(np.where(np.isfinite(d), d, -1))) for d in dist]

    ends = farthest(dijkstra(graph, False, [int(np.argmax(comp == c)) for c in present]))
    dist, pred = dijkstra(graph, False, ends, return_predecessors=True)
    paths = {}
    for c, a, b, row in zip(present, ends, farthest(dist), pred):
        path = [b]
        while path[-1] != a:
            path.append(row[path[-1]])
        paths[c] = np.stack([xs[path], ys[path]], 1).astype(np.float64)
    return paths


def smooth(path: np.ndarray, k: int) -> np.ndarray:
    """Box average along the path (ends kept fixed) to remove the pixel staircase."""
    if len(path) <= 2 * k:
        return path
    kernel = np.ones(2 * k + 1) / (2 * k + 1)
    out = path.copy()
    for c in range(2):
        out[k:-k, c] = np.convolve(path[:, c], kernel, mode="valid")
    return out


def chain(pieces: list) -> list:
    """Order pieces end to end, longest first, always attaching the nearest free end."""
    pieces = sorted(pieces, key=len, reverse=True)
    out = [pieces.pop(0)]
    while pieces:
        ends = (out[0][0], out[-1][-1])
        _, e, k, i = min(((np.linalg.norm(q[k] - ends[e]), e, k, i)
                          for i, q in enumerate(pieces) for e in (0, 1) for k in (0, -1)),
                         key=lambda c: c[0])
        q = pieces.pop(i)
        if e == 1:
            out.append(q if k == 0 else q[::-1])
        else:
            out.insert(0, q[::-1] if k == 0 else q)
    return out


# ---- polylines (x, y arrays of shape (n, 2)) ----------------------------------------------
def arclen(p: np.ndarray) -> np.ndarray:
    """Cumulative arc length at each vertex (0 at the first)."""
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def point_at(p: np.ndarray, s: np.ndarray, t: float) -> np.ndarray:
    """Point at arc length t along p (s = arclen(p))."""
    return np.array([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])


def sample(pieces: list, n: int) -> tuple[np.ndarray, list[int]]:
    """n points evenly spaced by arc length over the pieces (never in a gap), ends included.
    Inner piece ends are generally NOT among the points (see sample_pieces_with_ends)."""
    lens = [arclen(p) for p in pieces]
    bounds = np.cumsum([0.0] + [l[-1] for l in lens])           # piece starts on the joint scale
    s = np.linspace(0.0, bounds[-1], n)
    k = np.clip(np.searchsorted(bounds, s, side="right") - 1, 0, len(pieces) - 1)
    pts = [point_at(pieces[j], lens[j], t - bounds[j]) if len(pieces[j]) > 1 else pieces[j][0]
           for j, t in zip(k, s)]
    return np.asarray(pts), k.tolist()


def resample_step(p: np.ndarray, step: float) -> np.ndarray:
    """Points every ~step px along p, both ends kept exactly."""
    if len(p) < 2:
        return p.copy()
    s = arclen(p)
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    return np.stack([point_at(p, s, t) for t in np.linspace(0.0, s[-1], n)])


def sample_pieces_with_ends(pieces: list, n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    n points over the ordered pieces such that BOTH ends of every piece are points (a gap is
    then exactly the step between the last point of one piece and the first of the next).
    Every piece gets 2 points, the remaining n - 2 * len(pieces) go to the pieces in proportion
    to their length (largest remainder); within a piece the points are evenly spaced.
    Returns (points [n, 2], piece index [n]). Needs n >= 2 * len(pieces).
    """
    m = len(pieces)
    if n < 2 * m:
        raise ValueError(f"{n} points cannot hold the ends of {m} pieces")
    lens = [arclen(p) if len(p) > 1 else np.zeros(1) for p in pieces]
    L = np.array([l[-1] for l in lens])
    extra = n - 2 * m
    quota = extra * L / L.sum() if L.sum() > 0 else np.full(m, extra / m)
    counts = 2 + np.floor(quota).astype(int)
    for j in np.argsort(-(quota - np.floor(quota)))[: n - counts.sum()]:
        counts[j] += 1
    pts, idx = [], []
    for j, (p, l, c) in enumerate(zip(pieces, lens, counts)):
        if len(p) == 1:
            pts += [p[0]] * c
        else:
            pts += [point_at(p, l, t) for t in np.linspace(0.0, l[-1], c)]
        idx += [j] * c
    return np.asarray(pts, np.float64), np.asarray(idx, np.int64)


def _clip_segment(a: np.ndarray, b: np.ndarray, hi: tuple[float, float]):
    """Liang-Barsky: parameter range (t0, t1) of segment a -> b inside [0, hi[0]] x [0, hi[1]], or None."""
    t0, t1, d = 0.0, 1.0, b - a
    for k in range(2):
        for p, q in ((-d[k], a[k]), (d[k], hi[k] - a[k])):
            if p == 0:
                if q < 0:
                    return None
            elif p < 0:
                t0 = max(t0, q / p)
            else:
                t1 = min(t1, q / p)
    return (t0, t1) if t0 <= t1 else None


def clip_polyline(p: np.ndarray, width: int, height: int) -> list:
    """
    Clip a polyline to the image (pixel coords, 0 <= x < width, 0 <= y < height). A polyline that
    leaves and re-enters the image becomes several. Returns [(points, start_cut, end_cut)], where
    start_cut / end_cut say that the end was made by the image border.
    """
    hi = (width - 1e-3, height - 1e-3)
    if len(p) == 1:
        q = p[0]
        return [(p.copy(), False, False)] if 0 <= q[0] <= hi[0] and 0 <= q[1] <= hi[1] else []
    out, cur, start_cut = [], None, False
    for a, b in zip(p[:-1], p[1:]):
        c = _clip_segment(a, b, hi)
        if c is None:
            if cur is not None:
                out.append((np.asarray(cur), start_cut, True))
                cur = None
            continue
        t0, t1 = c
        if cur is None:
            cur, start_cut = [a + t0 * (b - a)], t0 > 0
        cur.append(a + t1 * (b - a))
        if t1 < 1:
            out.append((np.asarray(cur), start_cut, True))
            cur = None
    if cur is not None:
        out.append((np.asarray(cur), start_cut, False))
    return out


# ---- mask -> centerline chain (GT pipeline of sample_centerline_points.py, also used to decode
#      predicted masks: polyline.decode_mask_heatmaps) -----------------------------------------------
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
