"""
Settings and shared runtime helpers.

Every script accepts:
    --config my.yaml          YAML with any subset of the fields below
    --set lr=3e-4 batch_size=16   individual overrides
Keys of removed features (REMOVED_KEYS) are ignored with a warning, so the config.yaml of older
runs still loads.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import random
import warnings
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
    splits_dir: str = "splits"
    output_dir: str = "outputs/exp1"        # checkpoints, history.csv, eval results
    train_json: str = "splits/merged/train.json"
    val_json: str = "splits/merged/val.json"
    test_json: str = "splits/merged/test.json"
    # Prefix rewrites applied to frame/mask paths when JSONs are loaded, e.g.
    # {"/content/data": "/home/me/needle/data"} for JSONs created on Colab.
    path_remap: dict[str, str] = field(default_factory=dict)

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

    # ---- centerline (split JSONs from scripts/make_splits.py carry ordered centerline_points) ----
    max_centerline_points: int = 20         # sparse points used for the false-end targets
    cl_sigma: float = 2.0                   # shaft-field centerline heat: gaussian sigma (px at img_size)
    dir_band_px: float = 4.0                # shaft-field tangent target on mask pixels this close to the centerline

    # ---- model ----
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
    presence_dropout: float = 0.1           # dropout before the visibility logits
    presence_source: str = "heatmap"        # what decides "visible" at eval: "heatmap" peak > presence_thresh,
                                            # "head": sigmoid(head) > presence_thresh, or "head_and_peak":
                                            # head as above AND heatmap peak > peak_thresh[tail, tip], or
                                            # "polyline": the polyline end is typed "endpoint" with
                                            # probability > poly_end_thresh (coordinates stay the heatmap argmax)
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

    # ---- ordered visible-shaft polyline (see docs/ordered_shaft/README.md, polyline.py) ----
    # Needs split JSONs with centerline points (dense "centerline_pieces" preferred, see
    # scripts/add_centerline_pieces.py). Pixel values of the losses are px at img_size.
    shaft_fields: bool = False              # dense head: centerline heat + tail->tip tangent on the decoder output
    polyline_head: bool = False             # ordered points (tail side -> tip side), breaks, end types
    poly_points: int = 16                   # K points; every visible piece gets both its ends
    poly_dense_points: int = 64             # GT polyline resolution for the curve loss and the metrics
    poly_min_piece_px: float = 2.0          # visible pieces shorter than this (px at img_size) are dropped
    field_hidden_channels: int = 32
    poly_d_model: int = 128
    poly_layers: int = 3                    # transformer decoder layers (queries <- stride-16 tokens)
    poly_heads: int = 4
    poly_refine_steps: int = 2              # local refinement stages after the transformer
    poly_refine_max_px: float = 8.0         # max shift per refinement stage (px at img_size)
    poly_dropout: float = 0.1
    # loss weights
    field_heat_weight: float = 1.0          # focal loss on the centerline heat
    field_tangent_weight: float = 0.5       # 1 - cos(pred, GT tangent) on shaft pixels of oriented frames
    poly_pts_weight: float = 0.05           # per px: Huber distance of each ordered point to its GT point
    poly_curve_weight: float = 0.05         # per px: two-way point-to-polyline distance (shape, not spacing)
    poly_break_weight: float = 0.5          # BCE on the break between consecutive points
    poly_break_pos_weight: float = 5.0
    poly_end_weight: float = 0.5            # CE on each end's type: endpoint / occluded end / image border
    poly_huber_px: float = 2.0
    # shape prior on the predicted points (ablation): none | convex | ellipse | ellipse_strict | convex_ellipse
    poly_reg: str = "none"
    poly_reg_convex_weight: float = 1.0     # hinge on turns against the majority turning direction (sin units)
    poly_reg_ellipse_weight: float = 0.05   # per px beyond the deadband
    poly_reg_start_epoch: int = 10          # 0 weight before this epoch ...
    poly_reg_ramp_epochs: int = 5           # ... then a linear ramp to full weight
    poly_convex_margin_deg: float = 2.0     # turns smaller than this are free (noise, near-straight needles)
    poly_ell_tau_px: float = 1.0            # relaxed ellipse: deadband = max(tau, GT residual + margin)
    poly_ell_margin_px: float = 0.5
    poly_ell_gt_max_resid_px: float = 2.0   # relaxed ellipse: only where the GT points fit an ellipse this well
    poly_ell_min_turn_deg: float = 20.0     # ... and the visible GT arc turns at least this much,
    poly_ell_min_chord_px: float = 60.0     # ... or has >= 2 pieces spanning at least this chord
    # evaluation (px at metric_ref_size)
    poly_tol_px: list[float] = field(default_factory=lambda: [5.0, 10.0])   # curve precision / recall radii
    poly_break_tol_px: float = 20.0         # a predicted break counts if its midpoint is this close to a GT gap
    poly_break_thresh: float = 0.0          # decoding: break where logit > this (ln(poly_break_pos_weight) = P > 0.5
                                            # after undoing the BCE pos_weight; 0 = the trained logit's sign)
    poly_break_merge: bool = True           # decoding: a run of adjacent breaks keeps only its strongest one
    poly_end_thresh: float = 0.5            # presence_source "polyline": endpoint probability above this
    # mask + heatmap post-processing (evaluation, every model; polyline.decode_mask_heatmaps): the GT
    # centerline pipeline applied to the predicted mask and the predicted tail / tip -> "post_*" columns
    post_decode: bool = True
    post_smooth_px: int = 2                 # box smoothing half-window along the skeleton (px at img_size)
    post_min_piece_px: float = 4.0          # skeleton pieces shorter than this are dropped (px at img_size)
    field_smooth_px: int = 2                # arm E1 (polyline.decode_fields): the same smoothing of the decoded
                                            # centerline skeleton (0 = none, the decoder before 2026-12-07)
    # medial-axis curvature metrics (polyline.curvature_metrics; px at metric_ref_size)
    curv_near_px: float = 10.0              # a predicted vertex is scored only if it is this close to the GT shaft

    # ---- training ----
    frame_stride: int = 1                   # train.py only: keep every n-th eligible frame of each video (in frame
                                            # order) in the train AND val loaders; evaluate.py always uses all frames
    epochs: int = 60
    lr: float = 1e-4
    weight_decay: float = 0.05
    freeze_encoder_epochs: int = 5
    early_stop_patience: int = 15
    amp: bool = True                        # CUDA only
    # speed (no effect on the model)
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
                                            # "dice_f1" = Dice + mean keypoint F1 (tail, tip),
                                            # "dice_f1_poly" = dice_f1 + polyline curve F1 at poly_tol_px[0]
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
        dropped = []
        for key, value in d.items():
            if key not in names:
                if key in REMOVED_KEYS or key.startswith(("dino_", "ell_")):
                    dropped.append(key)
                    continue
                raise KeyError(f"Unknown config key: {key}")
            setattr(self, key, _coerce(getattr(self, key), value, key))
        if dropped:
            named = [k for k in dropped if not k.startswith(("dino_", "ell_"))]
            more = len(dropped) - len(named)
            warnings.warn(f"ignoring {len(dropped)} config keys of removed features ({', '.join(named)}"
                          + (f" and {more} dino_* / ell_* keys" if more else "") + ")", stacklevel=3)


# keys of removed features (DINO prior / distillation, decoder necks, mask ellipse regularizer, mask /
# endpoint gating, local visibility head, old split options); old run configs still load
REMOVED_KEYS = {
    "augmented_dir", "split_videos", "every_nframes", "force_visible_videos", "centerline_targets",
    "model_arch", "decoder_channels", "neck_dilation", "presence_head_type", "presence_roi",
    "presence_roi_stride_px", "presence_label_smoothing", "mask_gate", "mask_gate_thresh", "endpoint_gate_px",
    "endpoint_min_area_px",
}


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
