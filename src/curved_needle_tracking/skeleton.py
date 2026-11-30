"""
Mask -> centerline helpers used by scripts/sample_centerline_points.py: thinning, the longest
path through each piece's skeleton, smoothing, and chaining pieces end to end.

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
