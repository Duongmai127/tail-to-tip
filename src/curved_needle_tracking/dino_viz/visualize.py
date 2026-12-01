"""
Per-frame figures (Step 4). For every frame marked `viz` in frames.csv and every cached layer:
  <model>/L<layer>/similarity   cosine similarity to the global needle prototype
  <model>/L<layer>/contrast     max sim to needle parts - max sim to background clusters
  <model>/L<layer>/parts        nearest prototype (needle parts in colour, background clusters in grays)
  <model>/L<layer>/query        tip / middle / tail query patches -> same frame and another video's frame
  <model>/L<layer>/pca          PCA-to-RGB fit on all patches; fit on needle patches only
  <model>/L<last>/attention     last-block attention from the needle patches, per head + mean
  <model>/layers                similarity map at every cached layer side by side
The needle covers ~0.5 % of the patches, so every figure has a full-frame row and a second row
zoomed to the needle's bounding box (same maps, same colour scale).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Callable

import numpy as np
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score

from . import prototypes as protos
from .cache import Frame, load_frames, model_layers
from .config import DinoVizConfig
from .data import NEEDLE, frames_table, point_to_patch, query_points, read_frame_rgb, read_mask
from .plotting import (DIV, SEQ, SERIES, TEXT2, colorbar, draw_contour, gray, img_ax, overlay, plt,
                       rgb_of, save, set_zoom, upsample, zoom_box)

QUERY_COLORS = {"tip": SERIES[0], "end A": SERIES[0], "middle": SERIES[1], "tail": SERIES[2], "end B": SERIES[2]}
Panel = tuple[str, Callable]          # (title, draw(ax))


def _name(fr: Frame) -> str:
    return f"{fr.video_key}_{fr.frame_id}.png"


def _title(fr: Frame) -> str:
    return f"{fr.video_id}  frame {fr.frame_id}"


def _auc(score: np.ndarray, lab: np.ndarray) -> float:
    m = lab != -1
    y = lab[m] == NEEDLE
    return float(roc_auc_score(y, score[m])) if 0 < y.sum() < len(y) else float("nan")


def _pca_rgb(f: np.ndarray, P: dict, key: str) -> np.ndarray:
    proj = (f - P[f"{key}_mean"]) @ P[f"{key}_comp"].T
    return np.clip((proj - P[f"{key}_lo"]) / np.maximum(P[f"{key}_hi"] - P[f"{key}_lo"], 1e-9), 0, 1)


def full_and_zoom(panels: list[Panel], box, suptitle: str, size: float = 3.6):
    """One row of panels on the full frame, the same panels below zoomed to `box`."""
    n = len(panels)
    fig, ax = plt.subplots(2, n, figsize=(size * n + 1.2, size * 2 + 0.6), squeeze=False,
                           layout="constrained")
    for j, (title, draw) in enumerate(panels):
        for i in range(2):
            draw(ax[i, j])
            ax[i, j].set_title(title if i == 0 else f"{title} (zoom)", loc="left", fontsize=8.5)
        set_zoom(ax[1, j], box)
    fig.suptitle(suptitle, x=0.01, ha="left", color=TEXT2)
    return fig, ax


class FrameJob:
    def __init__(self, cfg: DinoVizConfig, model: str):
        self.cfg = cfg
        self.model = model
        self.out = cfg.model_dir(model)

    def __call__(self, args) -> None:
        fr, row, other, other_row, layers, query = args
        cfg = self.cfg
        rgb = read_frame_rgb(row["frame_path"])
        mask = read_mask(row["mask_path"])
        box = zoom_box(mask)
        cov = fr.coverage()
        lab = fr.labels(cfg.needle_cov_thresh).ravel()
        P = {l: protos.load(cfg, self.model, l) for l in layers}
        F = {l: fr.feats(l) for l in layers}
        sims = {l: F[l] @ P[l]["global"] for l in layers}
        for l in layers:
            head = f"{self.model}  L{l}  {_title(fr)}"
            self.similarity(fr, rgb, mask, box, sims[l], P[l], lab, l, head)
            self.contrast(fr, rgb, mask, box, F[l], P[l], lab, l, head)
            self.parts(fr, rgb, mask, box, F[l], P[l], l, head)
            self.pca(fr, rgb, mask, box, F[l], P[l], cov, l, head)
        self.layers(fr, rgb, mask, box, sims, P, lab, layers)
        self.attention(fr, rgb, mask, box)
        if query and other is not None:
            orgb = read_frame_rgb(other_row["frame_path"])
            omask = read_mask(other_row["mask_path"])
            qp = query_points(row, mask)
            qidx = {k: point_to_patch(v, rgb.shape[:2], fr.grid, cov, cfg.needle_cov_thresh) for k, v in qp.items()}
            for l in layers:
                self.query(fr, rgb, mask, box, F[l], qp, qidx, other, orgb, omask, other.feats(l), l)

    def _save(self, fig, l, kind, fr):
        save(fig, self.out / f"L{l:02d}" / kind / _name(fr), self.cfg.dpi)

    # ---- 1. similarity -----------------------------------------------------------------
    def similarity(self, fr, rgb, mask, box, s, P, lab, l, head):
        vmin, vmax = P["sim_range"]
        up = upsample(s.reshape(fr.grid), rgb.shape[:2])
        ov = overlay(rgb, up, SEQ, vmin, vmax, self.cfg.overlay_alpha, alpha_by_value=True)
        fig, ax = full_and_zoom([
            ("frame + mask", lambda a: img_ax(a, rgb, None, mask)),
            ("similarity overlay", lambda a: img_ax(a, ov, None, mask)),
            (f"cos to needle prototype, frame AUROC {_auc(s, lab):.3f}",
             lambda a: img_ax(a, up, None, mask, cmap=SEQ, vmin=vmin, vmax=vmax)),
        ], box, head)
        colorbar(fig, ax[:, -1].tolist(), SEQ, vmin, vmax, "cosine similarity (from background median)",
                 extend="min")
        self._save(fig, l, "similarity", fr)

    # ---- 2. contrast -------------------------------------------------------------------
    def contrast(self, fr, rgb, mask, box, f, P, lab, l, head):
        c = (f @ P["parts"].T).max(1) - (f @ P["bg"].T).max(1)
        lo, hi = P["contrast_range"]
        up = upsample(c.reshape(fr.grid), rgb.shape[:2])
        ov = overlay(rgb, up, DIV, lo, hi, self.cfg.overlay_alpha)
        fig, ax = full_and_zoom([
            ("frame + mask", lambda a: img_ax(a, rgb, None, mask)),
            ("contrast overlay", lambda a: img_ax(a, ov, None, mask)),
            (f"max sim needle parts - max sim bg, AUROC {_auc(c, lab):.3f}",
             lambda a: img_ax(a, up, None, mask, cmap=DIV, vmin=lo, vmax=hi)),
        ], box, head)
        colorbar(fig, ax[:, -1].tolist(), DIV, lo, hi, "red = needle-like, blue = background-like")
        self._save(fig, l, "contrast", fr)

    # ---- 3. part map -------------------------------------------------------------------
    def parts(self, fr, rgb, mask, box, f, P, l, head):
        kn, kb = len(P["parts"]), len(P["bg"])
        if kn > len(SERIES):
            raise ValueError(f"k_needle={kn} > {len(SERIES)} categorical colours")
        a = (f @ np.concatenate([P["parts"], P["bg"]]).T).argmax(1).reshape(fr.grid)
        cols = np.concatenate([rgb_of(SERIES[:kn]), np.linspace(0.92, 0.35, kb)[:, None].repeat(3, 1)])
        up = upsample(a, rgb.shape[:2], nearest=True).astype(int)
        alpha = np.where(up < kn, 0.85, 0.45)[..., None]
        im = np.clip(gray(rgb) * (1 - alpha) + cols[up] * alpha, 0, 1)
        fig, ax = full_and_zoom([
            ("frame + mask", lambda a: img_ax(a, rgb, None, mask)),
            ("nearest prototype", lambda a: img_ax(a, im, None, mask)),
        ], box, head, size=4.2)
        handles = [Patch(color=SERIES[i], label=f"needle part {i}: {int(P['part_sizes'][i])} patches, "
                                                f"{int(P['part_n_videos'][i])} video(s)") for i in range(kn)]
        handles.append(Patch(color="#9a9a9a", label=f"background clusters 0-{kb - 1} (grays)"))
        ax[0, -1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        self._save(fig, l, "parts", fr)

    # ---- 4. query points ---------------------------------------------------------------
    def query(self, fr, rgb, mask, box, f, qp, qidx, other, orgb, omask, of, l):
        names = list(qp)
        gh, gw = fr.grid
        maps = {k: (f @ f[qidx[k]], of @ f[qidx[k]]) for k in names}
        vals = np.concatenate([np.r_[np.delete(a, qidx[k]), b] for k, (a, b) in maps.items()])
        vmin, vmax = float(np.quantile(vals, 0.5)), float(vals.max())
        obox = zoom_box(omask)
        sy, sx = rgb.shape[0] / gh, rgb.shape[1] / gw
        ncol = 1 + len(names)
        fig, ax = plt.subplots(4, ncol, figsize=(3.3 * ncol + 1.2, 13.6), layout="constrained")
        for rows, im, m, b, label in (((0, 1), rgb, mask, box, "same frame"),
                                      ((2, 3), orgb, omask, obox, f"other video: {other.video_id} {other.frame_id}")):
            for r in rows:
                img_ax(ax[r, 0], im, label if r == rows[0] else f"{label} (zoom)", m)
                if rows[0] == 0:
                    for k in names:
                        ax[r, 0].plot(*qp[k], "o", ms=8, mfc=QUERY_COLORS[k], mec="white", mew=1.5)
                        ax[r, 0].annotate(k, qp[k], xytext=(6, 6), textcoords="offset points",
                                          color="white", fontsize=8)
        for j, k in enumerate(names, 1):
            a, b = maps[k]
            ova = overlay(rgb, upsample(a.reshape(gh, gw), rgb.shape[:2]), SEQ, vmin, vmax,
                          self.cfg.overlay_alpha, alpha_by_value=True)
            ovb = overlay(orgb, upsample(b.reshape(other.grid), orgb.shape[:2]), SEQ, vmin, vmax,
                          self.cfg.overlay_alpha, alpha_by_value=True)
            r, c = divmod(qidx[k], gw)
            for i in (0, 1):
                img_ax(ax[i, j], ova, f"query {k}" + (" (zoom)" if i else ""), mask)
                ax[i, j].add_patch(plt.Rectangle((c * sx, r * sy), sx, sy, fill=False, ec=QUERY_COLORS[k], lw=1.5))
                img_ax(ax[2 + i, j], ovb, f"query {k} -> other video" + (" (zoom)" if i else ""), omask)
        for j in range(ncol):
            set_zoom(ax[1, j], box)
            set_zoom(ax[3, j], obox)
        colorbar(fig, ax[:, -1].tolist(), SEQ, vmin, vmax, "cosine similarity to the query patch (from median)",
                 extend="min")
        fig.suptitle(f"{self.model}  L{l}  {_title(fr)}  (square = query patch)", x=0.01, ha="left", color=TEXT2)
        self._save(fig, l, "query", fr)

    # ---- 5. PCA ------------------------------------------------------------------------
    def pca(self, fr, rgb, mask, box, f, P, cov, l, head):
        hw = rgb.shape[:2]
        gh, gw = fr.grid
        a = _pca_rgb(f, P, "pca_all").reshape(gh, gw, 3)
        up_a = np.stack([upsample(a[..., i], hw) for i in range(3)], -1).clip(0, 1)
        n = _pca_rgb(f, P, "pca_needle").reshape(gh, gw, 3)
        up_n = np.stack([upsample(n[..., i], hw, nearest=True) for i in range(3)], -1)
        on = upsample((cov > 0).astype(np.float32), hw, nearest=True)[..., None] > 0.5
        im_n = np.where(on, up_n, gray(rgb, 0.6))
        va, vn = P["pca_all_var"], P["pca_needle_var"]
        fig, _ = full_and_zoom([
            ("frame + mask", lambda ax: img_ax(ax, rgb, None, mask)),
            (f"PCA on all patches (var {va[0]:.2f}/{va[1]:.2f}/{va[2]:.2f})", lambda ax: img_ax(ax, up_a, None, mask)),
            (f"PCA on needle patches (var {vn[0]:.2f}/{vn[1]:.2f}/{vn[2]:.2f})", lambda ax: img_ax(ax, im_n)),
        ], box, f"{head}   right: patches touching the mask, PCA fit on needle patches only")
        self._save(fig, l, "pca", fr)

    # ---- 6. attention ------------------------------------------------------------------
    def attention(self, fr, rgb, mask, box):
        att = fr.attention()
        if att is None:
            return
        a, prefix = att                                   # (H, N), (H, 1 + R)
        hw = rgb.shape[:2]

        def amap(m):
            return overlay(rgb, upsample(m.reshape(fr.grid), hw), SEQ, 0, np.quantile(m, 0.995), 0.9,
                           alpha_by_value=True)

        mean_im = amap(a.mean(0))
        panels = [("frame + mask", lambda ax: img_ax(ax, rgb, None, mask), None),
                  (f"mean of heads | reg {prefix.mean(0)[1:].sum():.2f}", lambda ax: img_ax(ax, mean_im, None, mask), None),
                  ("mean of heads (zoom)", lambda ax: img_ax(ax, mean_im, None, mask), box)]
        for h in range(a.shape[0]):
            im = amap(a[h])
            panels.append((f"h{h} | reg {prefix[h, 1:].sum():.2f}", lambda ax, im=im: img_ax(ax, im), None))
        ncol = 7
        nrow = int(np.ceil(len(panels) / ncol))
        fig, ax = plt.subplots(nrow, ncol, figsize=(2.7 * ncol, 2.85 * nrow), layout="constrained")
        ax = ax.ravel()
        for i, (t, draw, b) in enumerate(panels):
            draw(ax[i])
            ax[i].set_title(t, loc="left", fontsize=8)
            if i >= 3:
                draw_contour(ax[i], mask, lw=0.5)
            if b is not None:
                set_zoom(ax[i], b)
        for j in range(len(panels), len(ax)):
            ax[j].axis("off")
        n_blocks = fr.meta["n_blocks"]
        fig.suptitle(f"{self.model}  block {n_blocks} attention from the {fr.meta['n_attn_query']} needle patches "
                     f"(mean over queries; each map scaled to its p99.5; 'reg' = attention mass on the "
                     f"{fr.meta['n_registers']} registers)   {_title(fr)}", x=0.01, ha="left", color=TEXT2)
        self._save(fig, n_blocks, "attention", fr)

    # ---- 7. layer comparison ------------------------------------------------------------
    def layers(self, fr, rgb, mask, box, sims, P, lab, layers):
        panels = [("frame + mask", lambda a: img_ax(a, rgb, None, mask))]
        for l in layers:
            vmin, vmax = P[l]["sim_range"]
            up = upsample(sims[l].reshape(fr.grid), rgb.shape[:2])
            panels.append((f"L{l}  AUROC {_auc(sims[l], lab):.3f}  [{vmin:.2f}, {vmax:.2f}]",
                           lambda a, up=up, vmin=vmin, vmax=vmax: img_ax(a, up, None, mask, cmap=SEQ,
                                                                         vmin=vmin, vmax=vmax)))
        fig, _ = full_and_zoom(panels, box, f"{self.model}  cosine similarity to each layer's needle prototype, "
                                            f"colour range per layer [bg median, needle p99]   {_title(fr)}", size=3.2)
        save(fig, self.out / "layers" / _name(fr), self.cfg.dpi)


def run(cfg: DinoVizConfig, model: str, workers: int = 8) -> None:
    table = frames_table(cfg)
    viz = table[table["viz"]].reset_index(drop=True)
    frames = load_frames(cfg, model, viz)
    layers = model_layers(frames)
    # the "other video" frame for query maps: first viz frame of the next video (cyclic)
    vids = list(dict.fromkeys(viz["video_id"]))
    first = {v: viz.index[viz["video_id"] == v][0] for v in vids}
    jobs = []
    for fr, (_, row) in zip(frames, viz.iterrows()):
        o = first[vids[(vids.index(row["video_id"]) + 1) % len(vids)]] if len(vids) > 1 else None
        jobs.append((fr, row, frames[o] if o is not None else None, viz.loc[o] if o is not None else None,
                     layers, bool(row["query"])))
    job = FrameJob(cfg, model)
    from tqdm import tqdm
    if workers <= 1:
        for j in tqdm(jobs, desc=f"visualize {model}"):
            job(j)
    else:
        with ProcessPoolExecutor(workers) as ex:
            list(tqdm(ex.map(job, jobs), total=len(jobs), desc=f"visualize {model}"))
