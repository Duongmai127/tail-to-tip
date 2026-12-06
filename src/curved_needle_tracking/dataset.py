"""
Annotation I/O, albumentations transforms, NeedleDataset and DataLoaders.

Split JSONs are lists of:
    {"video_name", "frame_id", "type", "frame_path", "mask_path", "kp_source",
     "tail_coords", "tip_coords", "tail_occluded", "tip_occluded"}
Splits from scripts/make_splits.py add "centerline_points" (tail -> tip), "centerline_piece_index"
and "oriented" (false-end targets); scripts/add_centerline_pieces.py adds the dense
"centerline_pieces" (ordered-shaft targets).
"""

from __future__ import annotations

import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

from .config import worker_init_fn
from .skeleton import arclen, clip_polyline, sample_pieces_with_ends

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# polyline end types (poly_ends targets)
END_ENDPOINT, END_OCCLUDED, END_BORDER = 0, 1, 2
END_NAMES = ("endpoint", "occluded", "border")


# ---- annotation I/O + path remapping (e.g. JSONs made on Colab) -----------------
def remap_path(path: str, remap: dict[str, str]) -> str:
    """Replace the first matching prefix (longest prefixes tried first)."""
    for old in sorted(remap, key=len, reverse=True):
        if path.startswith(old):
            return remap[old] + path[len(old):]
    return path


def load_annotations(json_path: str | Path, remap: dict[str, str] | None = None) -> list[dict]:
    with open(json_path) as f:
        data = json.load(f)
    if not remap:
        return data
    for ann in data:
        for key in ("frame_path", "mask_path", "raw_mask_path", "kp_source"):
            if ann.get(key):
                ann[key] = remap_path(ann[key], remap)
    return data


def save_annotations(annotations: list[dict], json_path: str | Path) -> None:
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(annotations, f, indent=4)


def keypoint_validity(ann: dict) -> tuple[bool, bool]:
    """
    (tail_valid, tip_valid). A keypoint is used only if its coords exist AND it is
    not flagged occluded (some frames have coords despite occluded=True).
    """
    tail = ann.get("tail_coords") is not None and not ann.get("tail_occluded", True)
    tip = ann.get("tip_coords") is not None and not ann.get("tip_occluded", True)
    return tail, tip


# ---- transforms (albumentations >= 2.0) ----------------------------------------
def _keypoint_params() -> A.KeypointParams:
    # Keep every keypoint, also those pushed outside the image: the centerline points must
    # stay in order. NeedleDataset treats points outside the image as not visible, which is
    # what remove_invisible=True did for tail / tip.
    return A.KeypointParams(format="xy", label_fields=["keypoint_labels"], remove_invisible=False)


def build_transform(cfg, train: bool) -> A.Compose:
    resize = A.Resize(cfg.img_size, cfg.img_size, interpolation=cv2.INTER_LINEAR,
                      mask_interpolation=cv2.INTER_NEAREST)
    norm = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    if not train:
        return A.Compose([resize, *norm], keypoint_params=_keypoint_params())
    t = cfg.translate_percent
    return A.Compose([
        resize,
        A.Affine(rotate=(-cfg.rotate_limit, cfg.rotate_limit),
                 translate_percent={"x": (-t, t), "y": (-t, t)},
                 scale=tuple(cfg.scale_range),
                 fill=0, fill_mask=0, border_mode=cv2.BORDER_CONSTANT, p=1.0),
        # photometric: endoscopic lighting / specular variation
        A.RandomBrightnessContrast(brightness_limit=cfg.brightness_contrast_limit,
                                   contrast_limit=cfg.brightness_contrast_limit,
                                   p=cfg.brightness_contrast_p),
        A.GaussNoise(std_range=tuple(cfg.gauss_noise_std_range), p=cfg.gauss_noise_p),
        *norm,
    ], keypoint_params=_keypoint_params())


# ---- targets --------------------------------------------------------------------
def _zero_radius(sigma: float) -> int:
    """Distance beyond which exp(-d^2 / (2 sigma^2)) is exactly 0 in float32 (exponent < -110)."""
    return int(np.ceil(sigma * np.sqrt(220.0))) + 1


def gaussian_window(x: float, y: float, height: int, width: int, sigma: float):
    """The non-zero window of a 2D gaussian centred at (x, y), peak 1.0: (values [h,w] float32,
    (row slice, col slice)), or None. Outside the window the float32 value is exactly 0, so pasting it
    into zeros gives the same array as evaluating every pixel, ~10x faster."""
    r = _zero_radius(sigma)
    x0, x1 = max(int(np.floor(x)) - r, 0), min(int(np.ceil(x)) + r + 1, width)
    y0, y1 = max(int(np.floor(y)) - r, 0), min(int(np.ceil(y)) + r + 1, height)
    if x0 >= x1 or y0 >= y1:
        return None
    xx, yy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)), (slice(y0, y1), slice(x0, x1))


def generate_gaussian_heatmap(x: float, y: float, height: int, width: int, sigma: float) -> np.ndarray:
    """2D gaussian centred at (x, y) in pixel coords, peak value 1.0."""
    out = np.zeros((height, width), np.float32)
    g = gaussian_window(x, y, height, width, sigma)
    if g is not None:
        out[g[1]] = g[0]
    return out


def render_centerline(points: np.ndarray, piece: np.ndarray, height: int, width: int,
                      sigma: float, band_px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Ordered centerline points (pixel coords, tail -> tip) -> targets.

    Segments join consecutive points of the same piece (never across a gap between pieces);
    segments partly outside the image are clipped.

    Returns
        heat      [H, W]     gaussian of the distance to the nearest segment, peak 1
        tangent   [2, H, W]  unit direction (towards the tip) of the nearest segment, on
                             pixels within band_px of a segment, else 0
        band      [H, W]     bool, distance to the nearest segment <= band_px
    """
    line = np.zeros((height, width), np.uint8)
    tx = np.zeros((height, width), np.float32)
    ty = np.zeros((height, width), np.float32)
    for k in range(len(points) - 1):
        if piece[k] != piece[k + 1]:
            continue
        d = points[k + 1] - points[k]
        n = float(np.hypot(*d))
        if n < 1e-6:
            continue
        a = tuple(int(v) for v in np.round(points[k] * 16))       # 4 fractional bits (shift=4)
        b = tuple(int(v) for v in np.round(points[k + 1] * 16))
        cv2.line(line, a, b, 1, 1, cv2.LINE_8, 4)
        cv2.line(tx, a, b, float(d[0] / n), 1, cv2.LINE_8, 4)
        cv2.line(ty, a, b, float(d[1] / n), 1, cv2.LINE_8, 4)
    heat = np.zeros((height, width), np.float32)
    tangent = np.zeros((2, height, width), np.float32)
    band = np.zeros((height, width), bool)
    bx, by, bw, bh = cv2.boundingRect(line)                # box of the drawn pixels
    if bw == 0 or bh == 0:
        return heat, tangent, band
    # distance transform only in that box plus a margin: farther pixels have heat exactly 0 (float32)
    # and lie outside the band, so the result equals the whole-image transform, several times faster
    m = max(_zero_radius(sigma), int(np.ceil(band_px)) + 1)
    y0, y1 = max(by - m, 0), min(by + bh + m, height)
    x0, x1 = max(bx - m, 0), min(bx + bw + m, width)
    dist, (iy, ix) = ndimage.distance_transform_edt(line[y0:y1, x0:x1] == 0, return_indices=True)
    heat[y0:y1, x0:x1] = np.exp(-dist ** 2 / (2 * sigma ** 2))
    b = dist <= band_px
    band[y0:y1, x0:x1] = b
    tangent[:, y0:y1, x0:x1] = np.stack([tx[y0:y1, x0:x1][iy, ix], ty[y0:y1, x0:x1][iy, ix]]) * b
    return heat, tangent, band


def false_end_points(pts: np.ndarray, piece: np.ndarray, tail_visible: bool, tip_visible: bool) -> list:
    """
    Needle ends that are neither the tail nor the tip, from the ordered (tail -> tip)
    centerline: both sides of every gap between mask pieces (grasper jaw cuts), and the
    chain end on the side of a hidden endpoint (where the needle enters tissue). With no
    endpoint visible both chain ends are hidden ends. Returns a list of (x, y).
    """
    n = len(pts)
    if n == 0:
        return []
    out = []
    for k in range(n - 1):
        if piece[k] != piece[k + 1]:
            out += [pts[k], pts[k + 1]]
    if not tail_visible:
        out.append(pts[0])
    if not tip_visible:
        out.append(pts[-1])
    return out


def label_pieces(ann: dict) -> list:
    """The record's visible centerline pieces (tail -> tip), original image px: the dense
    "centerline_pieces" when present, else "centerline_points" split by piece index."""
    pcs = ann.get("centerline_pieces")
    if pcs:
        return [np.asarray(q, np.float64).reshape(-1, 2) for q in pcs if len(q)]
    pts = np.asarray(ann.get("centerline_points") or [], np.float64).reshape(-1, 2)
    idx = np.asarray(ann.get("centerline_piece_index") or [0] * len(pts))[:len(pts)]
    return [pts[idx == j] for j in dict.fromkeys(idx.tolist())]


def subsample_frames(data: list[dict], stride: int) -> list[dict]:
    """Every stride-th record of each video, in frame order (stride 1 = unchanged, original order)."""
    if stride <= 1:
        return data
    by_video: dict[str, list[dict]] = {}
    for ann in data:
        by_video.setdefault(ann["video_name"], []).append(ann)
    out = []
    for anns in by_video.values():
        out += sorted(anns, key=lambda a: int(a["frame_id"]))[::stride]
    return out


# ---- dataset ------------------------------------------------------------------
class NeedleDataset(Dataset):
    """
    Returns image, mask [1,H,W], heatmap [2,H,W] (tail, tip), normalized keypoints [4], kp_valid [2].

    With polyline_points = K > 0 (ordered visible shaft, see docs/ordered_shaft/README.md) also,
    built from the dense "centerline_pieces" of the record (else from centerline_points split by
    piece index), after augmentation and clipped to the image; px at img_size:
        poly_points        [K,2]     tail side -> tip side; both ends of every visible piece are points
        poly_breaks        [K-1]     1 where points k and k+1 lie on different pieces (a gap)
        poly_ends          [2]       type of the first / last point: 0 endpoint (the tail / tip itself),
                                     1 occluded end (tissue, grasper, label stops), 2 image border
        poly_valid         []        0 if nothing of the needle is visible (all poly targets then 0)
        poly_oriented      []        1 if the order is known (a tail or tip is labelled visible)
        poly_dense         [M,2]     the same pieces with M points (curve loss, metrics)
        poly_dense_piece   [M]       piece index per dense point (-1 when invalid)
    and with field_targets=True (shaft-field head) the dense maps drawn from these pieces:
        centerline_heatmap [1,H,W]   gaussian (sigma cl_sigma) around the visible centerline
        direction          [2,H,W]   unit tail -> tip tangent on mask pixels within dir_band_px of it
        direction_weight   [1,H,W]   1 where direction is defined (0 on frames without a known order)

    With false_ends=True also
        false_end_map      [2,H,W]   (tail, tip) gaussians (sigma false_end_sigma) at needle
                                     ends that are not that keypoint (see false_end_points);
                                     points within 3 sigma of the channel's own visible
                                     keypoint are left out
    """

    def __init__(self, json_path, transform=None, img_size: int = 512,
                 tail_sigma: float = 6.0, tip_sigma: float = 3.0,
                 path_remap: dict[str, str] | None = None, max_points: int = 20, cl_sigma: float = 2.0,
                 dir_band_px: float = 4.0, false_ends: bool = False, false_end_sigma: float = 3.0,
                 frame_stride: int = 1, polyline_points: int = 0, poly_dense_points: int = 64,
                 poly_min_piece_px: float = 2.0, field_targets: bool = True):
        self.data = subsample_frames(load_annotations(json_path, path_remap), frame_stride)
        self.transform = transform
        self.img_size = img_size
        self.sigmas = {"tail": tail_sigma, "tip": tip_sigma}
        self.max_points = max_points
        self.cl_sigma = cl_sigma
        self.dir_band_px = dir_band_px
        self.false_ends = false_ends
        self.false_end_sigma = false_end_sigma
        self.poly_points = polyline_points
        self.poly_dense_points = poly_dense_points
        self.poly_min_piece_px = poly_min_piece_px
        self.field_targets = field_targets

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        ann = self.data[idx]
        image = cv2.imread(ann["frame_path"])
        mask = cv2.imread(ann["mask_path"], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(f"Could not read {ann['frame_path']} or {ann['mask_path']} "
                                    f"(if the JSON was made elsewhere, set path_remap)")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = (mask > 0).astype(np.uint8)

        # all keypoints go through the transform in one list, in a fixed order:
        # [tail?, tip?, centerline points...]
        tail_valid, tip_valid = keypoint_validity(ann)
        keypoints, labels = [], []
        if tail_valid:
            keypoints.append(tuple(ann["tail_coords"]))
            labels.append("tail")
        if tip_valid:
            keypoints.append(tuple(ann["tip_coords"]))
            labels.append("tip")
        cl_pts = (ann.get("centerline_points") or [])[:self.max_points] if self.false_ends else []
        cl_start = len(keypoints)
        keypoints += [tuple(p) for p in cl_pts]
        labels += ["cl"] * len(cl_pts)
        pc_start, pc_lens = len(keypoints), []
        if self.poly_points:
            for pc in label_pieces(ann):
                keypoints += [tuple(q) for q in pc]
                labels += ["pc"] * len(pc)
                pc_lens.append(len(pc))

        if self.transform is not None:
            out = self.transform(image=image, mask=mask, keypoints=keypoints, keypoint_labels=labels)
            image, mask = out["image"], out["mask"]
            moved = np.asarray(out["keypoints"], np.float32).reshape(-1, 2)
        else:
            moved = np.asarray(keypoints, np.float32).reshape(-1, 2)
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if not torch.is_tensor(mask):
            mask = torch.from_numpy(mask)

        H, W = mask.shape[-2:]
        inside = lambda p: 0 <= p[0] < W and 0 <= p[1] < H
        kept = {name: moved[i] for i, name in enumerate(labels) if name in ("tail", "tip") and inside(moved[i])}

        # Heatmap channels stay all-zero for keypoints that aren't visible
        kp = np.zeros(4, dtype=np.float32)
        kp_valid = np.zeros(2, dtype=np.float32)
        heatmap = np.zeros((2, H, W), dtype=np.float32)
        for k, name in enumerate(("tail", "tip")):
            if name in kept:
                x, y = kept[name]
                kp[2 * k], kp[2 * k + 1] = x / self.img_size, y / self.img_size
                kp_valid[k] = 1.0
                g = gaussian_window(x, y, H, W, self.sigmas[name])
                if g is not None:
                    heatmap[k][g[1]] = g[0]

        sample = {
            "image": image,
            "mask": mask.unsqueeze(0).float(),
            "heatmap": torch.from_numpy(heatmap),
            "keypoints": torch.from_numpy(kp),
            "kp_valid": torch.from_numpy(kp_valid),
            "frame_path": ann["frame_path"],
        }
        cl_moved = moved[cl_start:cl_start + len(cl_pts)]
        if self.poly_points:
            bounds = np.cumsum([pc_start] + pc_lens)
            pieces = [moved[a:b].astype(np.float64) for a, b in zip(bounds[:-1], bounds[1:])]
            sample.update(self._polyline_targets(ann, pieces, kept, mask, H, W))
        if self.false_ends:
            piece = np.asarray((ann.get("centerline_piece_index") or [0] * len(cl_moved))[:len(cl_moved)])
            fe = np.zeros((2, H, W), dtype=np.float32)
            for q in false_end_points(cl_moved, piece, tail_valid, tip_valid):
                if not (0 <= q[0] < W and 0 <= q[1] < H):
                    continue
                g = None                                  # window of q's gaussian, computed once
                for k, name in enumerate(("tail", "tip")):
                    if name in kept and np.hypot(*(q - kept[name])) < 3 * self.false_end_sigma:
                        continue                      # too close to this channel's own keypoint
                    if g is None:
                        g = gaussian_window(q[0], q[1], H, W, self.false_end_sigma)
                    if g is not None:
                        np.maximum(fe[k][g[1]], g[0], out=fe[k][g[1]])
            sample["false_end_map"] = torch.from_numpy(fe)
        return sample

    def _polyline_targets(self, ann: dict, pieces: list, kept: dict, mask: torch.Tensor, H: int, W: int) -> dict:
        K, M = self.poly_points, self.poly_dense_points
        clipped = [c for p in pieces for c in clip_polyline(p, W, H)]
        lens = [arclen(c[0])[-1] if len(c[0]) > 1 else 0.0 for c in clipped]
        keep = [c for c, l in zip(clipped, lens) if l >= self.poly_min_piece_px]
        if len(keep) > K // 2:                       # more pieces than the points can hold: keep the longest
            order = sorted(np.argsort([-arclen(c[0])[-1] for c in keep])[:K // 2])
            keep = [keep[i] for i in order]
        oriented = bool(ann.get("oriented", False))
        out = {"poly_points": np.zeros((K, 2), np.float32), "poly_breaks": np.zeros(K - 1, np.float32),
               "poly_ends": np.full(2, END_OCCLUDED, np.int64), "poly_valid": np.float32(0), "poly_oriented": np.float32(oriented),
               "poly_dense": np.zeros((M, 2), np.float32), "poly_dense_piece": np.full(M, -1, np.int64)}
        if keep:
            polys = [c[0] for c in keep]
            pts, idx = sample_pieces_with_ends(polys, K)
            dense, didx = sample_pieces_with_ends(polys, M)

            def end_type(kp, q, cut):
                if kp in kept and np.hypot(*(q - kept[kp])) <= 1.0:
                    return END_ENDPOINT
                return END_BORDER if cut else END_OCCLUDED

            out.update(poly_points=pts.astype(np.float32), poly_breaks=(idx[1:] != idx[:-1]).astype(np.float32),
                       poly_ends=np.array([end_type("tail", polys[0][0], keep[0][1]),
                                           end_type("tip", polys[-1][-1], keep[-1][2])], np.int64),
                       poly_valid=np.float32(1), poly_dense=dense.astype(np.float32), poly_dense_piece=didx)
        res = {k: torch.as_tensor(v) for k, v in out.items()}
        if not self.field_targets:
            return res
        heat = np.zeros((H, W), np.float32)
        tangent = np.zeros((2, H, W), np.float32)
        weight = np.zeros((H, W), np.float32)
        if keep:
            allp = np.concatenate(polys)
            piece = np.concatenate([np.full(len(q), j) for j, q in enumerate(polys)])
            heat, tangent, band = render_centerline(allp, piece, H, W, self.cl_sigma, self.dir_band_px)
            weight = (band & (mask.numpy() > 0) & oriented).astype(np.float32)
            tangent = tangent * weight
        res.update(centerline_heatmap=torch.from_numpy(heat).unsqueeze(0), direction=torch.from_numpy(tangent),
                   direction_weight=torch.from_numpy(weight).unsqueeze(0))
        return res


def build_dataset(cfg, split: str, augment: bool | None = None, frame_stride: int = 1,
                  poly_targets: bool | None = None) -> NeedleDataset:
    """split in {"train", "val", "test"}; augmentation defaults to on for train only.
    frame_stride > 1 keeps every n-th frame of each video (train.py passes cfg.frame_stride).
    poly_targets: build the ordered-shaft GT (default: when a shaft head is on; evaluation passes True so
    that every model, the baseline included, is scored on the ordered shaft). The dense field maps are
    rendered only for the shaft-field head."""
    json_path = {"train": cfg.train_json, "val": cfg.val_json, "test": cfg.test_json}[split]
    augment = (split == "train") if augment is None else augment
    if poly_targets is None:
        poly_targets = cfg.polyline_head or cfg.shaft_fields
    return NeedleDataset(json_path, transform=build_transform(cfg, train=augment),
                         img_size=cfg.img_size, tail_sigma=cfg.tail_sigma, tip_sigma=cfg.tip_sigma,
                         path_remap=cfg.path_remap, max_points=cfg.max_centerline_points, cl_sigma=cfg.cl_sigma,
                         dir_band_px=cfg.dir_band_px, false_ends=cfg.false_end_weight > 0,
                         false_end_sigma=cfg.false_end_sigma, frame_stride=frame_stride,
                         polyline_points=cfg.poly_points if poly_targets else 0,
                         poly_dense_points=cfg.poly_dense_points, poly_min_piece_px=cfg.poly_min_piece_px,
                         field_targets=cfg.shaft_fields)


def build_loader(cfg, dataset: Dataset, shuffle: bool, pin_memory: bool = True) -> DataLoader:
    extra = dict(persistent_workers=True, prefetch_factor=2) if cfg.num_workers > 0 else {}
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=cfg.num_workers, pin_memory=pin_memory,
                      worker_init_fn=worker_init_fn, **extra)
