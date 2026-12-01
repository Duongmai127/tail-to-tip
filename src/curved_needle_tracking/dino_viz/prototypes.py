"""
Per-layer prototypes from the cache:
  global   robust (coverage-weighted, iteratively trimmed) mean of needle patches
  parts    spherical k-means (k_needle) on needle patches, + per-cluster video counts
  bg       spherical k-means (k_background) on sampled background patches
  pca_all / pca_needle   3-component PCA for the RGB views
  lovo/<video_key>/{global, parts, bg}   the same built without that video (for metrics)
Saved to <out_dir>/<model>/prototypes/L<layer>.npz (+ part_videos_L<layer>.csv).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .cache import Frame
from .config import DinoVizConfig
from .data import BACKGROUND, NEEDLE


@dataclass
class Pool:
    """Patches gathered from all frames for one layer."""
    x: torch.Tensor          # (n, C) unit vectors
    w: torch.Tensor          # (n,) coverage weights (1 for background)
    is_needle: np.ndarray    # (n,) bool
    video: np.ndarray        # (n,) video_key
    frame: np.ndarray        # (n,) frame index into the frames list


def gather(frames: list[Frame], layer: int, cfg: DinoVizConfig, device) -> Pool:
    rng = np.random.default_rng(cfg.seed)
    xs, ws, nd, vids, fidx = [], [], [], [], []
    for i, fr in enumerate(frames):
        f = fr.feats(layer)
        cov = fr.coverage().ravel()
        lab = fr.labels(cfg.needle_cov_thresh).ravel()
        ni = np.flatnonzero(lab == NEEDLE)
        bi = np.flatnonzero(lab == BACKGROUND)
        bi = rng.choice(bi, min(cfg.bg_samples_per_frame, len(bi)), replace=False)
        idx = np.concatenate([ni, bi])
        xs.append(f[idx])
        ws.append(np.concatenate([cov[ni], np.ones(len(bi), np.float32)]))
        nd.append(np.r_[np.ones(len(ni), bool), np.zeros(len(bi), bool)])
        vids.append(np.full(len(idx), fr.video_key, object))
        fidx.append(np.full(len(idx), i))
    x = F.normalize(torch.from_numpy(np.concatenate(xs)).to(device), dim=-1)
    return Pool(x, torch.from_numpy(np.concatenate(ws)).to(device), np.concatenate(nd),
                np.concatenate(vids), np.concatenate(fidx))


def robust_mean(x: torch.Tensor, w: torch.Tensor, trim_frac: float, iters: int) -> torch.Tensor:
    """Coverage-weighted mean direction; `iters` times drop the trim_frac least similar and recompute."""
    keep = torch.ones(len(x), dtype=torch.bool, device=x.device)
    p = F.normalize((x * w[:, None]).sum(0), dim=0)
    for _ in range(iters):
        s = x @ p
        s[~keep] = float("inf")
        n_drop = int(trim_frac * keep.sum().item())
        if n_drop == 0:
            break
        keep[torch.topk(s, n_drop, largest=False).indices] = False
        p = F.normalize((x[keep] * w[keep, None]).sum(0), dim=0)
    return p


def spherical_kmeans(x: torch.Tensor, w: torch.Tensor, k: int, iters: int, restarts: int,
                     seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted cosine k-means with k-means++ init. Returns (centers (k, C) unit, assignment (n,))."""
    n = len(x)
    k = min(k, n)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best = None
    for _ in range(restarts):
        # k-means++ on cosine distance
        c = [x[torch.randint(n, (1,), generator=g).item()]]
        d = 1 - x @ c[0]
        for _ in range(1, k):
            prob = (d.clamp_min(0) ** 2 * w).cpu().double()
            j = torch.multinomial(prob / prob.sum(), 1, generator=g).item() if prob.sum() > 0 else \
                torch.randint(n, (1,), generator=g).item()
            c.append(x[j])
            d = torch.minimum(d, 1 - x @ x[j])
        c = torch.stack(c)
        for _ in range(iters):
            sim = x @ c.T
            a = sim.argmax(1)
            new = torch.zeros_like(c).index_add_(0, a, x * w[:, None])
            empty = new.norm(dim=1) == 0
            if empty.any():                         # re-seed empty clusters at the worst-fit points
                worst = sim.max(1).values.argsort()[: int(empty.sum())]
                new[empty] = x[worst]
            new = F.normalize(new, dim=1)
            if torch.allclose(new, c, atol=1e-6):
                c = new
                break
            c = new
        a = (x @ c.T).argmax(1)
        obj = ((x * c[a]).sum(1) * w).sum().item()
        if best is None or obj > best[0]:
            best = (obj, c, a)
    return best[1], best[2]


def pca3(x: torch.Tensor, n_max: int, seed: int) -> dict[str, np.ndarray]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    if len(x) > n_max:
        x = x[torch.randperm(len(x), generator=g)[:n_max].to(x.device)]
    mean = x.mean(0)
    _, s, v = torch.linalg.svd(x - mean, full_matrices=False)
    comp = v[:3]
    # fix sign so the largest-magnitude loading is positive (stable colours across runs)
    sign = torch.sign(comp.gather(1, comp.abs().argmax(1, keepdim=True)))
    comp = comp * sign
    proj = (x - mean) @ comp.T
    lo, hi = torch.quantile(proj, 0.01, dim=0), torch.quantile(proj, 0.99, dim=0)
    var = (s ** 2) / (s ** 2).sum()
    return {"mean": mean.cpu().numpy(), "comp": comp.cpu().numpy(), "lo": lo.cpu().numpy(),
            "hi": hi.cpu().numpy(), "var": var[:3].cpu().numpy()}


def build(pool: Pool, cfg: DinoVizConfig, sel: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    """global / parts / bg prototypes from the pool (optionally restricted to a boolean selection)."""
    sel = np.ones(len(pool.x), bool) if sel is None else sel
    nmask = torch.from_numpy(sel & pool.is_needle).to(pool.x.device)
    bmask = torch.from_numpy(sel & ~pool.is_needle).to(pool.x.device)
    xn, wn = pool.x[nmask], pool.w[nmask]
    xb, wb = pool.x[bmask], pool.w[bmask]
    if len(xn) == 0 or len(xb) == 0:
        raise ValueError("no needle or no background patches to build prototypes from")
    glob = robust_mean(xn, wn, cfg.trim_frac, cfg.trim_iters)
    parts, a_n = spherical_kmeans(xn, wn, cfg.k_needle, cfg.kmeans_iters, cfg.kmeans_restarts, cfg.seed)
    bg, _ = spherical_kmeans(xb, wb, cfg.k_background, cfg.kmeans_iters, cfg.kmeans_restarts, cfg.seed + 1)
    return {"global": glob, "parts": parts, "bg": bg, "assign_needle": a_n}


def run(cfg: DinoVizConfig, model: str, frames: list[Frame], layers: list[int], device) -> None:
    out = cfg.model_dir(model) / "prototypes"
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted({f.video_key for f in frames})
    for layer in layers:
        pool = gather(frames, layer, cfg, device)
        P = build(pool, cfg)
        save = {k: v.cpu().numpy() for k, v in P.items() if k != "assign_needle"}

        # which videos feed each needle part
        a = P["assign_needle"].cpu().numpy()
        nv = pool.video[pool.is_needle]
        tab = pd.crosstab(pd.Series(nv, name="video_key"), pd.Series(a, name="part"))
        tab.to_csv(out / f"part_videos_L{layer:02d}.csv")
        save["part_sizes"] = np.bincount(a, minlength=len(save["parts"]))
        save["part_n_videos"] = (tab > 0).sum(0).reindex(range(len(save["parts"])), fill_value=0).to_numpy()

        # display ranges for similarity / contrast maps (shared across frames of this layer)
        s_g = (pool.x @ P["global"]).cpu().numpy()
        # colour range starts at the background median: half the background is the lightest colour
        save["sim_range"] = np.array([np.quantile(s_g[~pool.is_needle], 0.5),
                                      np.quantile(s_g[pool.is_needle], 0.99)])
        con = ((pool.x @ P["parts"].T).max(1).values - (pool.x @ P["bg"].T).max(1).values).cpu().numpy()
        lim = float(np.quantile(np.abs(con), 0.99))
        save["contrast_range"] = np.array([-lim, lim])

        for name, sel in (("pca_all", None), ("pca_needle", pool.is_needle)):
            x = pool.x if sel is None else pool.x[torch.from_numpy(sel).to(pool.x.device)]
            for k, v in pca3(x, cfg.pca_fit_samples, cfg.seed).items():
                save[f"{name}_{k}"] = v

        for v in videos:
            if len(videos) < 2:
                break
            L = build(pool, cfg, pool.video != v)
            for k in ("global", "parts", "bg"):
                save[f"lovo/{v}/{k}"] = L[k].cpu().numpy()
        np.savez(out / f"L{layer:02d}.npz", **save)
        print(f"[{model}] L{layer:02d}: needle={int(pool.is_needle.sum())} bg={int((~pool.is_needle).sum())} "
              f"part sizes={save['part_sizes'].tolist()} videos/part={save['part_n_videos'].tolist()}")


def load(cfg: DinoVizConfig, model: str, layer: int) -> dict[str, np.ndarray]:
    p = cfg.model_dir(model) / "prototypes" / f"L{layer:02d}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run the 'prototypes' step")
    return dict(np.load(p, allow_pickle=False))
