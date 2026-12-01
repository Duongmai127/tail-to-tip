"""
DINO patch-feature analysis of the needle. Steps (each reruns independently, all read the cache):

  select       pick frames per video -> <out_dir>/frames.csv
  extract      cache L2-normalised fp16 patch tokens + coverage + last-block attention
  prototypes   global / part / background prototypes, PCA, leave-one-video-out prototypes
  visualize    per-frame figures
  metrics      LOVO AUROC / AP, histograms, UMAP, metrics.csv, summary plots
  all          everything above in order

    python -m curved_needle_tracking.dino_viz all --config configs/local/dino_viz.yaml
    python -m curved_needle_tracking.dino_viz visualize --config ... --set models=[dinov3_vitl16]
"""

from __future__ import annotations

import argparse

import pandas as pd

from ..config import resolve_device, seed_everything
from .config import DinoVizConfig, add_args

STEPS = ("select", "extract", "prototypes", "visualize", "metrics")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS + ("all",))
    add_args(ap)
    ap.add_argument("--workers", type=int, default=8, help="processes for 'visualize'")
    ap.add_argument("--overwrite", action="store_true", help="re-extract cached frames")
    ap.add_argument("--no-umap", action="store_true")
    a = ap.parse_args()
    cfg = DinoVizConfig.load(a.config, a.overrides)
    cfg.root.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.root / "config.yaml")
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    steps = STEPS if a.step == "all" else (a.step,)

    if "select" in steps:
        from .data import select_frames
        df = select_frames(cfg)
        df.to_csv(cfg.root / "frames.csv", index=False)
        per = df.groupby("video_id").size()
        print(f"selected {len(df)} frames from {df['video_id'].nunique()} videos "
              f"({per.min()}-{per.max()} per video); viz {int(df['viz'].sum())}, query {int(df['query'].sum())}; "
              f"flagged (< {cfg.min_needle_patches} needle patches) {int(df['flag_few_needle'].sum())}")

    for model in cfg.models:
        if "extract" in steps:
            from .backbones import extract
            from .data import frames_table
            log = pd.DataFrame(extract(cfg, model, frames_table(cfg), device, a.overwrite))
            cfg.model_dir(model).mkdir(parents=True, exist_ok=True)
            log.to_csv(cfg.model_dir(model) / "needle_patch_counts.csv", index=False)
            flagged = log[log["flag_few_needle"]]
            print(f"[{model}] needle patches per frame: median {log['n_needle'].median():.0f}, "
                  f"min {log['n_needle'].min()}; {len(flagged)} frames flagged")
            for _, r in flagged.iterrows():
                print(f"   FLAG {r['video_id']} {r['frame_id']}: {r['n_needle']} needle patches")
        if "prototypes" in steps:
            from . import prototypes
            from .cache import load_frames, model_layers
            from .data import frames_table
            frames = load_frames(cfg, model, frames_table(cfg))
            prototypes.run(cfg, model, frames, model_layers(frames), device)
        if "visualize" in steps:
            from . import visualize
            visualize.run(cfg, model, a.workers)
        if "metrics" in steps:
            from . import metrics
            metrics.run(cfg, model, device, umap_too=not a.no_umap)
    if "metrics" in steps:
        from . import metrics
        metrics.compare_models(cfg)


if __name__ == "__main__":
    main()
