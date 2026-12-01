"""Shared figure helpers: palette, colormaps, overlays, mask contours."""

from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

# categorical slots in fixed order (validated palette, light mode)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"
CONTOUR = "#00e5ff"        # mask outline on photos: needs to pop on red tissue, not a data colour

# sequential: single blue ramp (light -> dark); diverging: blue <- gray -> red
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#9e1c1d"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def upsample(grid_vals: np.ndarray, hw: tuple[int, int], nearest: bool = False) -> np.ndarray:
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.resize(grid_vals.astype(np.float32), (hw[1], hw[0]), interpolation=interp)


def gray(rgb: np.ndarray, dim: float = 0.85) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255 * dim
    return np.repeat(g[..., None], 3, -1)


def overlay(rgb: np.ndarray, vals: np.ndarray, cmap, vmin: float, vmax: float, alpha: float,
            alpha_by_value: bool = False) -> np.ndarray:
    """Blend a colour-mapped value map over a grayscale copy of the frame."""
    t = np.clip((vals - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    col = cmap(t)[..., :3]
    a = alpha * (np.sqrt(t)[..., None] if alpha_by_value else 1.0)
    base = 0.5 + 0.5 * gray(rgb, 1.0)          # washed-out frame so dark high values stand out
    return np.clip(base * (1 - a) + col * a, 0, 1)


def draw_contour(ax, mask: np.ndarray, color: str = CONTOUR, lw: float = 0.8) -> None:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        c = c[:, 0]
        ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=color, lw=lw)


def img_ax(ax, im, title: str | None = None, mask: np.ndarray | None = None, **kw):
    h = ax.imshow(im, **kw)
    if mask is not None:
        draw_contour(ax, mask)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, loc="left")
    return h


def colorbar(fig, ax, cmap, vmin, vmax, label: str, extend: str = "neither"):
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02, extend=extend)
    cb.set_label(label, color=TEXT2)
    cb.outline.set_visible(False)
    return cb


def zoom_box(mask: np.ndarray, pad: float = 0.6, min_side: int = 280) -> tuple[float, float, float, float]:
    """Square box (x0, x1, y0, y1) around the mask, padded by `pad` x its size, at least min_side px."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, w, 0, h
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = min(max((max(np.ptp(xs), np.ptp(ys)) + 1) * (1 + 2 * pad), min_side), max(h, w))
    x0 = float(np.clip(cx - side / 2, 0, max(w - side, 0)))
    y0 = float(np.clip(cy - side / 2, 0, max(h - side, 0)))
    return x0, x0 + side, y0, y0 + side


def set_zoom(ax, box) -> None:
    x0, x1, y0, y1 = box
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)


def nudge(vals: list[float], min_gap: float) -> list[float]:
    """Spread label y-positions so neighbours are at least min_gap apart (keeps order)."""
    order = np.argsort(vals)
    out = np.array(vals, float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out.tolist()


def save(fig, path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rgb_of(hexes: list[str]) -> np.ndarray:
    return np.array([to_rgb(h) for h in hexes])
