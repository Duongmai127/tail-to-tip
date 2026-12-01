"""Read the per-frame feature cache written by backbones.extract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DinoVizConfig
from .data import patch_labels


@dataclass
class Frame:
    video_id: str
    video_key: str
    frame_id: str
    dir: Path
    meta: dict

    @property
    def grid(self) -> tuple[int, int]:
        return tuple(self.meta["grid"])

    def feats(self, layer: int) -> np.ndarray:
        return np.load(self.dir / f"L{layer:02d}.npy").astype(np.float32)

    def coverage(self) -> np.ndarray:
        return np.load(self.dir / "coverage.npy")

    def labels(self, thresh: float) -> np.ndarray:
        return patch_labels(self.coverage(), thresh)

    def attention(self) -> tuple[np.ndarray, np.ndarray] | None:
        p = self.dir / "attn_patches.npy"
        if not p.exists():
            return None
        return np.load(p), np.load(self.dir / "attn_prefix.npy")


def load_frames(cfg: DinoVizConfig, model: str, table: pd.DataFrame) -> list[Frame]:
    out = []
    for _, r in table.iterrows():
        d = cfg.cache_dir(model) / r["video_key"] / str(r["frame_id"])
        mp = d / "meta.json"
        if not mp.exists():
            raise FileNotFoundError(f"{mp} missing: run 'extract' for {model}")
        out.append(Frame(r["video_id"], r["video_key"], str(r["frame_id"]), d, json.loads(mp.read_text())))
    return out


def model_layers(frames: list[Frame]) -> list[int]:
    layers = frames[0].meta["layers"]
    for f in frames:
        if f.meta["layers"] != layers:
            raise ValueError(f"cache layers differ: {f.dir} has {f.meta['layers']} vs {layers}")
    return layers
