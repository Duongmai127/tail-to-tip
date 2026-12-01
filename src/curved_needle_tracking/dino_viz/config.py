"""
Settings for the DINO feature analysis (analysis / visualization only, no training).

    python -m curved_needle_tracking.dino_viz <step> --config configs/local/dino_viz.yaml \
        --set frames_per_video=3 out_dir=outputs/dino_viz_pilot
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..config import _coerce

# name -> (loader, patch size); see backbones.py
MODELS = ("dinov3_vitl16", "dinov2_vitl14_reg")


@dataclass
class DinoVizConfig:
    # ---- data ----
    splits: list[str] = field(default_factory=lambda: [
        "splits/eligible/train.json", "splits/eligible/val.json", "splits/eligible/test.json"])
    path_remap: dict[str, str] = field(default_factory=dict)
    videos: list[str] | None = None          # restrict to these video_name values (None = all)
    frames_per_video: int = 10               # evenly spaced in time over frames that pass min_needle_patches
    out_dir: str = "outputs/dino_viz"        # cache/, frames.csv, <model>/...

    # ---- model / features ----
    models: list[str] = field(default_factory=lambda: list(MODELS))
    resolution: int = 896                    # long side; both sides rounded to multiples of the patch size
    layers: dict[str, list[int]] = field(default_factory=dict)   # model -> 1-based block indices
    n_auto_layers: int = 4                   # if a model has no entry in `layers`: evenly spaced incl. the last
    apply_final_norm: bool = True            # final LayerNorm on intermediate layers (as get_intermediate_layers(norm=True))
    device: str = "auto"
    amp: bool = False                        # bf16 autocast for the forward pass

    # ---- mask -> patch labels ----
    needle_cov_thresh: float = 0.3           # needle if coverage >= this, background if == 0, else ignore
    min_needle_patches: int = 5              # frames below are flagged (and skipped when selecting)

    # ---- prototypes ----
    trim_frac: float = 0.1                   # robust mean: drop this fraction farthest from the prototype ...
    trim_iters: int = 2                      # ... this many times
    k_needle: int = 4
    k_background: int = 8
    bg_samples_per_frame: int = 256          # background patches sampled per frame for k-means / PCA / UMAP
    kmeans_iters: int = 50
    kmeans_restarts: int = 3
    pca_fit_samples: int = 50000

    # ---- visualization ----
    viz_frames_per_video: int = 3            # frames per video that get per-frame figures (subset of the cache)
    query_frames_per_video: int = 1          # frames per video that get query-point figures
    overlay_alpha: float = 0.6
    dpi: int = 110

    # ---- metrics ----
    hist_pairs: int = 20000
    umap_needle: int = 3000
    umap_background: int = 6000
    umap_neighbors: int = 30

    seed: int = 0

    # ---------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path | None = None, overrides: list[str] | None = None) -> "DinoVizConfig":
        cfg = cls()
        if path:
            with open(path) as f:
                cfg.update(yaml.safe_load(f) or {})
        for item in overrides or []:
            if "=" not in item:
                raise ValueError(f"Override must look like key=value, got {item!r}")
            key, raw = item.split("=", 1)
            cfg.update({key.strip(): yaml.safe_load(raw)})
        for m in cfg.models:
            if m not in MODELS:
                raise ValueError(f"unknown model {m!r}; choose from {MODELS}")
        return cfg

    def update(self, d: dict[str, Any]) -> None:
        names = {f.name for f in dataclasses.fields(self)}
        for key, value in d.items():
            if key not in names:
                raise KeyError(f"Unknown config key: {key}")
            setattr(self, key, _coerce(getattr(self, key), value, key))

    # paths
    @property
    def root(self) -> Path:
        return Path(self.out_dir)

    def cache_dir(self, model: str) -> Path:
        return self.root / "cache" / model

    def model_dir(self, model: str) -> Path:
        return self.root / model


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="YAML with any subset of DinoVizConfig fields.")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE")
