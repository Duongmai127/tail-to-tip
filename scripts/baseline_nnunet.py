"""
External baseline 1: nnU-Net (2D) as the segmenter, followed by the repo's mask + tail / tip
post-processing.

Four classes: 0 background, 1 needle (the filtered mask), 2 tail disk, 3 tip disk (radius kp_tol_px
at img_size, drawn over the needle where the keypoint is labelled visible). Frames are written at
img_size (768), so nnU-Net sees the same pixels as the repo's models, and train / val are the study's
splits (one fold: splits_final.json).

    # 1. nnU-Net raw dataset (train + val frames of cfg.train_json / cfg.val_json, every frame_stride-th)
    python scripts/baseline_nnunet.py export --config cfg.yaml --raw $nnUNet_raw
    # 2. nnU-Net itself
    nnUNetv2_plan_and_preprocess -d 501 -c 2d --verify_dataset_integrity
    cp $nnUNet_raw/Dataset501_NeedleShaft/splits_final.json $nnUNet_preprocessed/Dataset501_NeedleShaft/
    nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_100epochs
    # 3. the study's evaluation (val = splits/final_pieces, every frame)
    python scripts/baseline_nnunet.py evaluate --config cfg.yaml --out outputs/polyline/nnunet_s1 \
        --model-dir $nnUNet_results/Dataset501_NeedleShaft/nnUNetTrainer_100epochs__nnUNetPlans__2d \
        --set presence_source=heatmap presence_thresh=0.3 visibility_smoothing=majority majority_window=5 \
              val_json=splits/final_pieces/val.json

In the evaluation, nnU-Net's class probabilities stand in for the repo model's outputs: needle
mask = 1 - P(background), tail / tip heatmap = P(tail) / P(tip), so the same visibility rule
(peak > 0.3, 5-frame majority) and the same post-processing (post_* columns) apply. No test-time
mirroring (the repo's models have none). Compare it as nnunet:post.
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from curved_needle_tracking.config import Config, config_parser, resolve_device
from curved_needle_tracking.dataset import (IMAGENET_MEAN, IMAGENET_STD, keypoint_validity, load_annotations,
                                            subsample_frames)

DATASET = "Dataset{:03d}_NeedleShaft"
OVERRIDES = dict(shaft_fields=False, polyline_head=False, post_decode=True)


def case_id(ann: dict) -> str:
    return f"{re.sub('[^A-Za-z0-9]+', '_', ann['video_name']).strip('_')}_{ann['frame_id']}"


def export(cfg: Config, raw: Path, dataset_id: int, workers: int) -> None:
    d = raw / DATASET.format(dataset_id)
    (d / "imagesTr").mkdir(parents=True, exist_ok=True)
    (d / "labelsTr").mkdir(parents=True, exist_ok=True)
    size, radius = cfg.img_size, [max(1, round(r * cfg.img_size / cfg.metric_ref_size)) for r in cfg.kp_tol_px]

    def one(ann):
        cid = case_id(ann)
        img, m = cv2.imread(ann["frame_path"]), cv2.imread(ann["mask_path"], cv2.IMREAD_GRAYSCALE)
        if img is None or m is None:
            raise FileNotFoundError(f"{ann['frame_path']} / {ann['mask_path']}")
        h, w = img.shape[:2]
        if (h, w) != (size, size):          # original frames: resize like the repo's transform
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
            m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
        label = (m > 0).astype(np.uint8)
        for k, (name, vis) in enumerate(zip(("tail", "tip"), keypoint_validity(ann))):
            if vis:
                x, y = ann[f"{name}_coords"][0] * size / w, ann[f"{name}_coords"][1] * size / h
                if 0 <= x < size and 0 <= y < size:
                    cv2.circle(label, (int(round(x)), int(round(y))), radius[k], 2 + k, -1)
        cv2.imwrite(str(d / "imagesTr" / f"{cid}_0000.png"), img)
        cv2.imwrite(str(d / "labelsTr" / f"{cid}.png"), label)
        return cid

    split = {}
    for name, js in (("train", cfg.train_json), ("val", cfg.val_json)):
        anns = subsample_frames(load_annotations(js, cfg.path_remap), cfg.frame_stride)
        with ThreadPoolExecutor(workers) as ex:
            split[name] = list(ex.map(one, anns))
        print(f"{name}: {len(split[name])} frames from {js}")
    assert not set(split["train"]) & set(split["val"]), "train / val case ids overlap"
    (d / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": {"background": 0, "needle": 1, "tail": 2, "tip": 3},
        "numTraining": len(split["train"]) + len(split["val"]), "file_ending": ".png"}, indent=2))
    (d / "splits_final.json").write_text(json.dumps([split]))
    print(f"wrote {d} (copy splits_final.json to nnUNet_preprocessed/{d.name}/ after preprocessing)")


class NnunetAdapter(nn.Module):
    """NeedleModel interface for scripts/evaluate.run_evaluation from nnU-Net class probabilities."""

    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN)[:, None, None] * 255)
        self.register_buffer("std", torch.tensor(IMAGENET_STD)[:, None, None] * 255)

    def forward(self, image, return_aux=False):
        rgb = (image.float() * self.std + self.mean).round().clamp(0, 255).cpu().numpy()   # back to the 0-255 frame
        probs = []
        for x in rgb:
            _, p = self.predictor.predict_single_npy_array(x[:, None], {"spacing": [999, 1, 1]}, None, None, True)
            probs.append(torch.as_tensor(np.asarray(p, np.float32)[:, 0]))
        p = torch.stack(probs).to(image.device).clamp(1e-4, 1 - 1e-4)      # [B, 4, H, W]
        logit = lambda q: torch.log(q / (1 - q))
        out = (logit(1 - p[:, :1]).clamp(-10, 10), logit(p[:, 2:4]), None)
        return (*out, {}) if return_aux else out


def evaluate(cfg: Config, model_dir: Path, checkpoint: str, out: Path, split: str) -> None:
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    sys.path.insert(0, str(Path(__file__).parent))
    from evaluate import run_evaluation

    device = resolve_device(cfg.device)
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                           perform_everything_on_device=device.type == "cuda", device=device, verbose=False,
                           verbose_preprocessing=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(model_dir), use_folds=(0,), checkpoint_name=checkpoint)
    print(f"nnU-Net: {model_dir} fold 0 {checkpoint}")
    run_evaluation(cfg, split, model_dir / "fold_0" / checkpoint, out / f"{split}_eval", out / f"{split}_sequences",
                   figures=False, model=NnunetAdapter(pred).to(device).eval())


def main():
    p = config_parser(__doc__)
    p.add_argument("mode", choices=["export", "evaluate"])
    p.add_argument("--raw", help="export: nnUNet_raw folder")
    p.add_argument("--dataset-id", type=int, default=501)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--model-dir", help="evaluate: nnUNet_results/<dataset>/<trainer>__<plans>__2d")
    p.add_argument("--checkpoint", default="checkpoint_best.pth")
    p.add_argument("--out", default=None, help="evaluate: results root")
    p.add_argument("--split", default="val", choices=["val", "test"])
    a = p.parse_args()
    cfg = Config.load(a.config, a.overrides)
    for k, v in OVERRIDES.items():
        setattr(cfg, k, v)
    if a.mode == "export":
        export(cfg, Path(a.raw), a.dataset_id, a.workers)
    else:
        evaluate(cfg, Path(a.model_dir), a.checkpoint, Path(a.out), a.split)


if __name__ == "__main__":
    main()
