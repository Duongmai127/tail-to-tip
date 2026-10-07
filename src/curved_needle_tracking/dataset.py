"""
Annotation I/O, albumentations transforms, NeedleDataset and DataLoaders.

Split JSONs are lists of:
    {"video_name", "frame_id", "type", "frame_path", "mask_path", "kp_source",
     "tail_coords", "tip_coords", "tail_occluded", "tip_occluded"}
"""

from __future__ import annotations

import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from .config import worker_init_fn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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
        for key in ("frame_path", "mask_path", "kp_source"):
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
    # Keypoints pushed outside the image by the affine are dropped -> not visible
    return A.KeypointParams(format="xy", label_fields=["keypoint_labels"], remove_invisible=True)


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
        A.GaussNoise(p=cfg.gauss_noise_p),
        *norm,
    ], keypoint_params=_keypoint_params())


# ---- dataset ------------------------------------------------------------------
def generate_gaussian_heatmap(x: float, y: float, height: int, width: int, sigma: float) -> np.ndarray:
    """2D gaussian centred at (x, y) in pixel coords, peak value 1.0."""
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)).astype(np.float32)


class NeedleDataset(Dataset):
    """Returns image, mask [1,H,W], heatmap [2,H,W] (tail, tip), normalized keypoints [4], kp_valid [2]."""

    def __init__(self, json_path, transform=None, img_size: int = 512,
                 tail_sigma: float = 6.0, tip_sigma: float = 3.0,
                 path_remap: dict[str, str] | None = None):
        self.data = load_annotations(json_path, path_remap)
        self.transform = transform
        self.img_size = img_size
        self.sigmas = {"tail": tail_sigma, "tip": tip_sigma}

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

        tail_valid, tip_valid = keypoint_validity(ann)
        keypoints, labels = [], []
        if tail_valid:
            keypoints.append(tuple(ann["tail_coords"]))
            labels.append("tail")
        if tip_valid:
            keypoints.append(tuple(ann["tip_coords"]))
            labels.append("tip")

        if self.transform is not None:
            out = self.transform(image=image, mask=mask, keypoints=keypoints, keypoint_labels=labels)
            image, mask = out["image"], out["mask"]
            kept = dict(zip(out["keypoint_labels"], out["keypoints"]))
        else:
            kept = dict(zip(labels, keypoints))
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if not torch.is_tensor(mask):
            mask = torch.from_numpy(mask)

        # Heatmap channels stay all-zero for keypoints that aren't visible
        H, W = mask.shape[-2:]
        kp = np.zeros(4, dtype=np.float32)
        kp_valid = np.zeros(2, dtype=np.float32)
        heatmap = np.zeros((2, H, W), dtype=np.float32)
        for k, name in enumerate(("tail", "tip")):
            if name in kept:
                x, y = kept[name]
                kp[2 * k], kp[2 * k + 1] = x / self.img_size, y / self.img_size
                kp_valid[k] = 1.0
                heatmap[k] = generate_gaussian_heatmap(x, y, H, W, self.sigmas[name])

        return {
            "image": image,
            "mask": mask.unsqueeze(0).float(),
            "heatmap": torch.from_numpy(heatmap),
            "keypoints": torch.from_numpy(kp),
            "kp_valid": torch.from_numpy(kp_valid),
            "frame_path": ann["frame_path"],
        }


def build_dataset(cfg, split: str, augment: bool | None = None) -> NeedleDataset:
    """split in {"train", "val", "test"}; augmentation defaults to on for train only."""
    json_path = {"train": cfg.train_json, "val": cfg.val_json, "test": cfg.test_json}[split]
    augment = (split == "train") if augment is None else augment
    return NeedleDataset(json_path, transform=build_transform(cfg, train=augment),
                         img_size=cfg.img_size, tail_sigma=cfg.tail_sigma, tip_sigma=cfg.tip_sigma,
                         path_remap=cfg.path_remap)


def build_loader(cfg, dataset: Dataset, shuffle: bool, pin_memory: bool = True) -> DataLoader:
    extra = dict(persistent_workers=True, prefetch_factor=2) if cfg.num_workers > 0 else {}
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=cfg.num_workers, pin_memory=pin_memory,
                      worker_init_fn=worker_init_fn, **extra)
