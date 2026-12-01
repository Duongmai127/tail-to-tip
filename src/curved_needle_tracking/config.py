"""
Settings and shared runtime helpers.

All former notebook globals are fields of `Config`. Defaults match the notebook.
Every script accepts:
    --config my.yaml          YAML with any subset of the fields below
    --set lr=3e-4 batch_size=16   individual overrides
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


@dataclass
class Config:
    # ---- paths ----
    data_root: str = "data"                 # <data_root>/<video>/{frames/*.jpg, masks/*.png, keypoints.json}
    splits_dir: str = "splits"              # prepare_data writes raw/, augmented/, merged/ here
    augmented_dir: str = "data_augmented"   # rotated frames/masks
    output_dir: str = "outputs/exp1"        # checkpoints, history.csv, eval results
    train_json: str = "splits/merged/train.json"
    val_json: str = "splits/merged/val.json"
    test_json: str = "splits/merged/test.json"
    # Prefix rewrites applied to frame/mask paths when JSONs are loaded, e.g.
    # {"/content/data": "/home/me/needle/data"} for JSONs created on Colab.
    path_remap: dict[str, str] = field(default_factory=dict)

    # ---- video-level splits ----
    split_videos: dict[str, list[str]] = field(default_factory=lambda: {
        "train": ["trachea_4", "ch_suture1", "suture1", "ch_circlexy_1", "ch_circlexz_1", "ch_figure8_1"],
        "val": ["ch_ingrasp_rot1", "ch_linearz"],
        "test": ["ch_chicken_1"],
    })
    every_nframes: int = 4                  # train split only
    force_visible_videos: list[str] = field(default_factory=lambda: ["ch_ingrasp_rot1", "ch_linearz"])

    # ---- data ----
    img_size: int = 512
    batch_size: int = 32
    num_workers: int = 8
    tail_sigma: float = 6.0                 # heatmap gaussian sigma (px); tail is less precise
    tip_sigma: float = 3.0                  # tighter: tip is a sharp point
    rotate_limit: float = 50.0
    translate_percent: float = 0.1
    scale_range: list[float] = field(default_factory=lambda: [0.9, 1.1])
    brightness_contrast_limit: float = 0.2
    brightness_contrast_p: float = 0.5
    gauss_noise_p: float = 0.3
    # noise std as a fraction of the intensity range. albumentations 2.x defaults to
    # (0.2, 0.44), far stronger than the 1.x default this pipeline was written for.
    gauss_noise_std_range: list[float] = field(default_factory=lambda: [0.01, 0.04])

    # ---- centerline targets (need centerline_points in the split JSON, see make_splits.py) ----
    centerline_targets: bool = False        # also return centerline heatmap, direction field, points
    max_centerline_points: int = 20         # point lists are padded to this length
    cl_sigma: float = 2.0                   # centerline heatmap gaussian sigma (px, at img_size)
    dir_band_px: float = 4.0                # direction target on mask pixels this close to the centerline

    # ---- model ----
    model_arch: str = "unet"                # "unet" (model.NeedleModel) | "unet_necks" (model_necks.NeckNeedleModel)
    decoder_channels: list[int] = field(default_factory=lambda: [256, 128, 64, 32, 16])   # unet_necks only
    neck_dilation: int = 2                  # unet_necks: dilation of the endpoint neck's second conv
    encoder_name: str = "resnet34"
    encoder_weights: str | None = "imagenet"   # null in YAML = random init
    kp_hidden_channels: int = 64

    # ---- loss ----
    kp_heatmap_weight: float = 100.0
    kp_heatmap_pos_weight: float = 50.0     # upweights pixels near the gaussian peak vs background

    # ---- step 1: keypoint loss, visibility head, false-end negatives (defaults = baseline) ----
    kp_loss: str = "mse"                    # "mse": weighted MSE above (baseline) | "focal": CenterNet focal loss
    kp_focal_weight: float = 1.0            # weight of the focal loss (kp_heatmap_weight applies to "mse" only)
    focal_alpha: float = 2.0                # focal exponent on the prediction
    focal_beta: float = 4.0                 # down-weights negatives near a GT peak: (1 - gt)^beta
    presence_head: bool = False             # per-keypoint visibility logits from the deepest encoder features
    presence_weight: float = 1.0            # BCE weight of the visibility head
    presence_head_type: str = "global"      # "global": pooled deepest encoder features |
                                            # "local": + a roi x roi grid sampled around each predicted heatmap
                                            # peak from the decoder output and the stride-8 encoder features,
                                            # + the peak logit (sees the candidate endpoint's appearance)
    presence_roi: int = 5
    presence_roi_stride_px: float = 6.0     # grid spacing in input pixels (5 x 6 px = 30 px window at 768)
    presence_dropout: float = 0.1           # dropout before the visibility logits (global and local head)
    presence_label_smoothing: float = 0.0   # visibility BCE targets 0/1 -> eps/2 / 1-eps/2 (e.g. 0.05)
    presence_source: str = "heatmap"        # what decides "visible" at eval: "heatmap" peak > presence_thresh,
                                            # "head": sigmoid(head) > presence_thresh, or "head_and_peak":
                                            # head as above AND heatmap peak > peak_thresh[tail, tip]
    peak_thresh: list[float] = field(default_factory=lambda: [0.3, 0.3])   # (tail, tip), "head_and_peak" only
    # temporal smoothing of the visibility decision along each sequence (evaluation / inference;
    # frames whose numbers are not consecutive start a new stretch)
    visibility_smoothing: str = "none"      # "none" | "majority": centred majority vote over
                                            # majority_window frames (offline, uses future frames) |
                                            # "hysteresis": causal, on > hyst_on, off < hyst_off
                                            # (score = heatmap peak or head probability)
    majority_window: int = 5
    hyst_on: list[float] = field(default_factory=lambda: [0.35, 0.35])    # (tail, tip)
    hyst_off: list[float] = field(default_factory=lambda: [0.25, 0.25])   # (tail, tip)
    checkpoint: str | None = None           # evaluation: checkpoint to load (default <output_dir>/best_model.pt)
    false_end_weight: float = 0.0           # penalty on tail / tip heatmaps at false ends (0 = off)
    false_end_sigma: float = 3.0            # gaussian sigma (px at img_size) of a false end

    # ---- DINOv3 foreground prior (see dino_teacher.py, scripts/dino_teacher.py) ----
    dino_teacher_dir: str | None = None     # <dir>/maps/<video>/<frame>.npy S_needle maps; None = off
    dino_prior_head: bool = False           # 1-channel head on the decoder that predicts S_needle (student prior)
    dino_distill_weight: float = 0.0        # BCE(prior head, S_needle) weight (0 = no distillation)
    dino_distill_gt_union: bool = True      # target = max(S_needle, GT mask): never push GT needle pixels down
    dino_distill_neg_thresh: float = 0.2    # teacher-confident background: S_needle < this AND GT background ...
    dino_distill_neg_weight: float = 4.0    # ... gets this BCE weight (thread / stent / jaw rejection); else 1
    # evaluation-time gating (no effect on training)
    mask_gate: str = "none"                 # "none" | "student" (prior head) | "teacher" (S_needle maps):
                                            # drop predicted mask components whose mean gate value < mask_gate_thresh
    mask_gate_thresh: float = 0.5
    endpoint_gate_px: float = 0.0           # > 0: a tail / tip is "present" only if its heatmap peak lies within
                                            # this many ref px of a skeleton endpoint of the (gated) predicted mask
    endpoint_min_area_px: float = 20.0      # mask components smaller than this (ref px^2) have no endpoints

    # ---- ellipse regularizer (see ellipse_regularizer.py) ----
    ell_shape_weight: float = 0.05          # predicted mask pixels should lie on one ellipse
    ell_kp_weight: float = 0.02             # visible tail/tip should lie on that ellipse
    ell_start_epoch: int = 5                # 0 weight before this epoch...
    ell_ramp_epochs: int = 5                # ...then a linear ramp to full weight
    ell_pool: int = 4
    ell_prob_floor: float = 0.3
    ell_min_gt_pixels: int = 200
    ell_min_pred_pixels: int = 20
    ell_min_sample_dice: float = 0.5        # only regularize samples already roughly right (0 = off)
    ell_kp_radius: int = 5
    ell_huber_delta_px: float = 3.0
    ell_detach_conic_for_kp: bool = True

    # ---- training ----
    frame_stride: int = 1                   # train.py only: keep every n-th eligible frame of each video (in frame
                                            # order) in the train AND val loaders; evaluate.py always uses all frames
    epochs: int = 60
    lr: float = 1e-4
    weight_decay: float = 0.05
    freeze_encoder_epochs: int = 5
    early_stop_patience: int = 15
    amp: bool = True                        # CUDA only
    # speed (no effect on the model): measured on an A40, 768 px, batch 16, AMP, unet_necks:
    # 15.9 img/s -> 22.0 with channels_last + cudnn_benchmark -> 24.6 with compile_model
    channels_last: bool = False             # NHWC memory format for model and inputs (train + evaluation)
    cudnn_benchmark: bool = False           # let cuDNN pick the fastest conv algorithms (fixed input size)
    compile_model: bool = False             # torch.compile the training forward (~75 s warm-up, recompiles
                                            # once for the last partial batch and for eval mode)
    device: str = "auto"                    # auto | cuda | cuda:1 | mps | cpu
    seed: int = 29
    use_wandb: bool = False
    wandb_project: str = "needle-segmentation"

    # ---- evaluation ----
    presence_thresh: float = 0.5            # heatmap peak above this = "keypoint detected"
    px_err_target: float = 10.0             # px error at which the score penalty saturates
    metric_ref_size: int = 512              # pixel metrics / thresholds below are in pixels of an input of
                                            # this size, so runs with different img_size stay comparable
    id_near_px: float = 15.0                # endpoint predicted this close (ref px) to the OTHER endpoint = identity error
    kp_tol_px: list[float] = field(default_factory=lambda: [6.0, 4.0])   # (tail, tip) radius (ref px) of a correct keypoint
    select_score: str = "legacy"            # checkpoint selection: "legacy" = Dice + 0.5 presence acc - 0.5 px penalty,
                                            # "dice_f1" = Dice + mean keypoint F1 (tail, tip)
    n_qualitative: int = 20
    n_best_worst: int = 10

    # ---- (de)serialization ----
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path | None = None, overrides: list[str] | None = None) -> "Config":
        cfg = cls()
        if path:
            with open(path) as f:
                cfg.update(yaml.safe_load(f) or {})
        for item in overrides or []:
            if "=" not in item:
                raise ValueError(f"Override must look like key=value, got {item!r}")
            key, raw = item.split("=", 1)
            cfg.update({key.strip(): yaml.safe_load(raw)})
        return cfg

    def update(self, d: dict[str, Any]) -> None:
        names = {f.name for f in dataclasses.fields(self)}
        for key, value in d.items():
            if key not in names:
                raise KeyError(f"Unknown config key: {key}")
            setattr(self, key, _coerce(getattr(self, key), value, key))


def _coerce(current: Any, new: Any, name: str) -> Any:
    """Match the default's type (YAML reads '1e-4' as a string, '16' vs 16.0, etc.)."""
    if new is None or current is None:
        return new
    if isinstance(current, bool):
        if isinstance(new, str) and new.lower() in {"true", "false"}:
            return new.lower() == "true"
        if not isinstance(new, bool):
            raise TypeError(f"{name}: expected bool, got {new!r}")
        return new
    if isinstance(current, (int, float)) and isinstance(new, (int, float, str)) and not isinstance(new, bool):
        try:
            return type(current)(float(new)) if isinstance(current, int) else float(new)
        except ValueError as e:
            raise TypeError(f"{name}: expected {type(current).__name__}, got {new!r}") from e
    return new


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="YAML file with any subset of Config fields.")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE",
                        help="e.g. --set lr=3e-4 batch_size=16 output_dir=outputs/exp2")


def config_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    return parser


# ---- runtime helpers ---------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int) -> None:
    """Separate numpy/random seeds per DataLoader worker so augmentations differ."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, enabled: bool):
    """fp16 autocast on CUDA only; no-op elsewhere."""
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda")
    return contextlib.nullcontext()
