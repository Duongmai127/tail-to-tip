"""
DINOv3 foreground teacher: a prototype bank and per-frame needle-likelihood maps S_needle.

Bank (built from TRAINING videos only):
  needle   spherical k-means (k_needle) on "clean" needle patches: area coverage >= bank_min_cov
           AND the mask's skeleton passes through the patch (interior shaft / swage junction;
           tissue-dominated border patches are rejected)
  bg       spherical k-means (k_bg) on patches with zero coverage
  hard     (optional, k_hard > 0) hard-negative mining: a second pass over the bank frames collects
           background patches (zero coverage, not next to any needle patch) that the first bank still
           scores as needle (margin > 0: suture thread, stent struts, jaw edges, ...); their k-means
           clusters are appended to bg
Map per frame, on the DINO patch grid:
  margin = max_i cos(f, needle_i) - max_j cos(f, bg_j)
  S      = sigmoid(margin / tau)                 (stored as fp16, gh x gw)
Features: patch tokens of the chosen block(s) (default L18), final LayerNorm, L2-normalised;
with several blocks the normalised tokens are concatenated and renormalised.

Maps live at <teacher_dir>/maps/<video_key>/<frame_id>.npy, so any split JSON can look them up.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .dino_viz.data import video_key
from .skeleton import skeletonize


def map_path(teacher_dir: str | Path, video_name: str, frame_id: str) -> Path:
    return Path(teacher_dir) / "maps" / video_key(video_name) / f"{frame_id}.npy"


def load_map(teacher_dir, video_name: str, frame_id: str) -> np.ndarray | None:
    p = map_path(teacher_dir, video_name, frame_id)
    return np.load(p).astype(np.float32) if p.exists() else None


# ---- features ---------------------------------------------------------------------------------
class Teacher:
    def __init__(self, layers: list[int], resolution: int, device, model: str = "dinov3_vitl16"):
        from .dino_viz.backbones import Backbone
        self.bb = Backbone(model, device, apply_final_norm=True)
        self.layers = list(layers)
        self.resolution = resolution
        self.device = device

    @torch.no_grad()
    def features(self, rgb: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        """(N, C*) L2-normalised patch features and the (gh, gw) grid."""
        from .dino_viz.backbones import preprocess
        from .dino_viz.data import input_size
        H, W = input_size(*rgb.shape[:2], self.resolution, self.bb.patch)
        o = self.bb.forward(preprocess(rgb, (H, W), self.device), self.layers)
        f = torch.cat([F.normalize(o.feats[l], dim=-1) for l in self.layers], dim=-1)
        return F.normalize(f, dim=-1), (H // self.bb.patch, W // self.bb.patch)


def read_rgb_mask(ann: dict) -> tuple[np.ndarray, np.ndarray]:
    im = cv2.imread(ann["frame_path"], cv2.IMREAD_COLOR)
    m = cv2.imread(ann["mask_path"], cv2.IMREAD_GRAYSCALE)
    if im is None or m is None:
        raise FileNotFoundError(f"{ann['frame_path']} / {ann['mask_path']}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB), m > 127


def patch_stats(mask: np.ndarray, grid: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(coverage, skeleton-hit) per patch: area fraction of needle, and whether the skeleton crosses it."""
    gh, gw = grid
    cov = cv2.resize(mask.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    skel = skeletonize(mask) if mask.any() else np.zeros_like(mask)
    hit = cv2.resize(skel.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0
    return cov, hit


def prefetch(anns: list[dict], workers: int = 8):
    """Yield (ann, rgb, mask) with image decoding on a thread pool."""
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(read_rgb_mask, a) for a in anns[:workers * 2]]
        for i, a in enumerate(anns):
            rgb, m = futs[i].result()
            j = i + workers * 2
            if j < len(anns):
                futs.append(ex.submit(read_rgb_mask, anns[j]))
            futs[i] = None
            yield a, rgb, m


# ---- bank -------------------------------------------------------------------------------------
def build_bank(teacher: Teacher, anns: list[dict], *, bank_min_cov: float, require_skeleton: bool,
               k_needle: int, k_bg: int, bg_per_frame: int, seed: int, k_hard: int = 0) -> dict:
    from .dino_viz.prototypes import spherical_kmeans
    from tqdm import tqdm
    rng = np.random.default_rng(seed)
    needle, w_needle, bg, vids = [], [], [], []
    n_rejected_lowcov = n_rejected_noskel = 0
    for ann, rgb, mask in tqdm(prefetch(anns), total=len(anns), desc="bank features"):
        f, grid = teacher.features(rgb)
        cov, hit = patch_stats(mask, grid)
        cov, hit = cov.ravel(), hit.ravel()
        touched = cov > 0
        keep = (cov >= bank_min_cov) & (hit if require_skeleton else True)
        n_rejected_lowcov += int((touched & (cov < bank_min_cov)).sum())
        n_rejected_noskel += int(((cov >= bank_min_cov) & ~hit).sum()) if require_skeleton else 0
        ni = np.flatnonzero(keep)
        bi = np.flatnonzero(cov == 0)
        bi = rng.choice(bi, min(bg_per_frame, len(bi)), replace=False)
        needle.append(f[ni])
        w_needle.append(torch.from_numpy(cov[ni]).to(f.device))
        bg.append(f[bi])
        vids += [ann["video_name"]] * len(ni)
    xn, wn, xb = torch.cat(needle), torch.cat(w_needle), torch.cat(bg)
    cn, an = spherical_kmeans(xn, wn, k_needle, 50, 3, seed)
    cb, _ = spherical_kmeans(xb, torch.ones(len(xb), device=xb.device), k_bg, 50, 3, seed + 1)
    an = an.cpu().numpy()
    vids = np.array(vids)
    hard_stats = {}
    if k_hard > 0:
        cb, hard_stats = mine_hard_negatives(teacher, anns, cn, cb, k_hard, seed)
    return {"needle": cn.cpu().numpy(), "bg": cb.cpu().numpy(), **hard_stats,
            "needle_cluster_sizes": np.bincount(an, minlength=len(cn)),
            "needle_cluster_videos": np.array([len(set(vids[an == k])) for k in range(len(cn))]),
            "n_needle_patches": len(xn), "n_bg_patches": len(xb),
            "n_rejected_low_coverage": n_rejected_lowcov, "n_rejected_no_skeleton": n_rejected_noskel,
            "n_frames": len(anns), "n_videos": len({a["video_name"] for a in anns})}


def mine_hard_negatives(teacher: Teacher, anns: list[dict], needle: torch.Tensor, bg: torch.Tensor,
                        k_hard: int, seed: int, max_per_frame: int = 64) -> tuple[torch.Tensor, dict]:
    from .dino_viz.prototypes import spherical_kmeans
    from tqdm import tqdm
    rng = np.random.default_rng(seed + 7)
    hard, n_bg, n_fp = [], 0, 0
    kernel = np.ones((3, 3), np.uint8)
    for ann, rgb, mask in tqdm(prefetch(anns), total=len(anns), desc="hard negatives"):
        f, grid = teacher.features(rgb)
        cov, _ = patch_stats(mask, grid)
        far = cv2.dilate((cov > 0).astype(np.uint8), kernel) == 0          # not touching / next to needle
        _, margin = needle_map(f, needle, bg, 1.0)
        fp = far.ravel() & (margin.cpu().numpy() > 0)
        n_bg += int(far.sum())
        n_fp += int(fp.sum())
        idx = np.flatnonzero(fp)
        if len(idx):
            hard.append(f[rng.choice(idx, min(max_per_frame, len(idx)), replace=False)])
    stats = {"hard_bg_patches_scanned": n_bg, "hard_false_positive_patches": n_fp,
             "hard_false_positive_rate_before": n_fp / max(n_bg, 1)}
    if not hard:
        return bg, {**stats, "n_hard_clusters": 0}
    xh = torch.cat(hard)
    ch, ah = spherical_kmeans(xh, torch.ones(len(xh), device=xh.device), k_hard, 50, 3, seed + 2)
    bg2 = torch.cat([bg, ch])
    after = float(((xh @ needle.T).max(1).values - (xh @ bg2.T).max(1).values > 0).float().mean())
    return bg2, {**stats, "n_hard_clusters": len(ch), "n_hard_samples": len(xh),
                 "hard_cluster_sizes": np.bincount(ah.cpu().numpy(), minlength=len(ch)),
                 "hard_samples_still_positive_after": after}


def save_bank(path: Path, bank: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, needle=bank["needle"], bg=bank["bg"])
    stats = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in bank.items() if k not in ("needle", "bg")}
    (path.parent / "bank_meta.json").write_text(json.dumps({**meta, **stats}, indent=1))


def load_bank(teacher_dir: Path, device) -> tuple[torch.Tensor, torch.Tensor, dict]:
    z = np.load(Path(teacher_dir) / "bank.npz")
    meta = json.loads((Path(teacher_dir) / "bank_meta.json").read_text())
    return (torch.from_numpy(z["needle"]).to(device), torch.from_numpy(z["bg"]).to(device), meta)


def needle_map(f: torch.Tensor, needle: torch.Tensor, bg: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
    margin = (f @ needle.T).max(1).values - (f @ bg.T).max(1).values
    return torch.sigmoid(margin / tau), margin
