"""
External baseline: MID-POSE (Wei et al., MIDL 2026; MID-POSE/ in this repo), its single-class pose branch.

MID-POSE = an HRNetV2p-W32 + HRFPN YOLOv8-pose detector with a class-agnostic "instrumentness" score
(nc = 1), plus a second-stage RoI classifier (MIC) for the instrument type. With one instrument (the needle)
MIC has nothing to classify, so the baseline is the pose branch alone: the authors' model file
(ultralytics/cfg/models/v8/hrnetv2p-pose.yaml with kpt_shape [K, 3]), their backbone initialisation (the COCO
Faster R-CNN HRNetV2p-W32 checkpoint, MIDPOSE_DET_CKPT; their loader fills the backbone, not the HRFPN neck)
and their training recipe (HRNetV2p-pose/pitsurg/train_HRPitsurg.py) at our input size.

The needle is one object whose K keypoints are the K ordered GT points of the study (tail side -> tip side,
spread over the visible pieces, all visible), boxed by their extent + BOX_PAD px; frames without a visible
needle have no object. Evaluation: the highest-scoring detection; below CONF no shaft. There is no break or
end-type output: as for HRNet, a break is put between consecutive points more than 3x the median spacing
apart, and end types are not scored. Compare it as midpose:poly.

Runs in its own environment (~/venv-midpose: the project lock + ultralytics' dependencies) with
PYTHONPATH=MID-POSE, so the authors' modified ultralytics is imported; scripts/run_baselines.sh sets this up.

    python scripts/baseline_midpose.py export   --config cfg.yaml --data outputs/midpose_data
    python scripts/baseline_midpose.py train    --config cfg.yaml --data outputs/midpose_data --set output_dir=outputs/polyline/midpose_s29 seed=29
    python scripts/baseline_midpose.py evaluate --config cfg.yaml --out outputs/polyline/midpose_s29 --set output_dir=outputs/polyline/midpose_s29 ...
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from curved_needle_tracking.config import Config, config_parser, resolve_device
from curved_needle_tracking.dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataset, remap_path

REPO = Path(__file__).resolve().parents[1]
MODEL_YAML = REPO / "MID-POSE/ultralytics/cfg/models/v8/hrnetv2p-pose.yaml"
BOX_PAD = 6.0          # px at img_size around the points (about the needle half-width)
CONF = 0.25            # detection score below which the frame has no shaft (ultralytics' default)
OVERRIDES = dict(shaft_fields=False, polyline_head=True, post_decode=False, false_end_weight=0.0)
# train_HRPitsurg.py (80 epochs: run_baselines.sh passes epochs=80), with imgsz = ours and the study's seed
RECIPE = dict(mosaic=0.0, close_mosaic=0, degrees=20.0, hsv_h=0.02, hsv_s=0.7, hsv_v=0.5, cls=1.0, amp=False,
              pretrained=False, optimizer="SGD", epochs=80, batch=8, lr0=0.01, lrf=1.0, fliplr=0.0,
              warmup_epochs=0.0, erasing=0.0, auto_augment=None)


# ---- data: the study's splits in YOLO-pose layout --------------------------------------------------
def export(cfg: Config, data: Path) -> None:
    """images/<split>/<i>.<ext> (links to the frames), labels/<split>/<i>.txt, data.yaml. Train keeps every
    frame_stride-th frame like the repo's models; val is the training-time val split (checkpoint choice)."""
    from torch.utils.data import DataLoader
    K = cfg.poly_points
    for split in ("train", "val"):
        ds = build_dataset(cfg, split, augment=False, frame_stride=cfg.frame_stride if split == "train" else 1,
                           poly_targets=True)
        img_dir, lab_dir = data / "images" / split, data / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        loader = DataLoader(ds, batch_size=None, num_workers=cfg.num_workers, collate_fn=lambda x: x)
        n_obj = 0
        for i, item in enumerate(loader):
            src = Path(remap_path(ds.data[i]["frame_path"], cfg.path_remap))
            link = img_dir / f"{i:06d}{src.suffix}"
            if not link.is_symlink():
                link.symlink_to(src)
            rows = []
            if float(item["poly_valid"]) > 0.5:
                P = np.asarray(item["poly_points"], np.float64) / cfg.img_size          # [K, 2] normalised
                pad = BOX_PAD / cfg.img_size
                lo, hi = np.clip(P.min(0) - pad, 0, 1), np.clip(P.max(0) + pad, 0, 1)
                c, wh = (lo + hi) / 2, hi - lo
                kp = " ".join(f"{x:.6f} {y:.6f} 2" for x, y in P)
                rows.append(f"0 {c[0]:.6f} {c[1]:.6f} {wh[0]:.6f} {wh[1]:.6f} {kp}")
                n_obj += 1
            (lab_dir / f"{i:06d}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        print(f"{split}: {len(ds)} frames, {n_obj} with a needle -> {img_dir}")
    spec = dict(path=str(data.resolve()), train="images/train", val="images/val", kpt_shape=[K, 3],
                flip_idx=list(range(K)), names={0: "needle"})
    (data / "data.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    print(f"wrote {data / 'data.yaml'}")


def model_yaml(cfg: Config, out: Path) -> Path:
    """The authors' hrnetv2p-pose.yaml with nc = 1 and kpt_shape = [K, 3]."""
    spec = yaml.safe_load(MODEL_YAML.read_text())
    spec.update(nc=1, kpt_shape=[cfg.poly_points, 3])
    p = out / "hrnetv2p-pose-needle.yaml"
    p.write_text(yaml.safe_dump(spec, sort_keys=False))
    return p


def train(cfg: Config, data: Path) -> None:
    from ultralytics import YOLO
    if not Path(os.environ.get("MIDPOSE_DET_CKPT", "")).is_file():
        sys.exit("set MIDPOSE_DET_CKPT to faster_rcnn_hrnetv2p_w32_2x_coco.pth (the authors' backbone init)")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.yaml")
    recipe = dict(RECIPE, epochs=cfg.epochs)
    model = YOLO(str(model_yaml(cfg, out)), task="pose")
    model.train(data=str(data / "data.yaml"), imgsz=cfg.img_size, seed=cfg.seed, deterministic=True,
                workers=cfg.num_workers, device=0 if torch.cuda.is_available() else "cpu", plots=False,
                project=str(out.resolve()), name="yolo", exist_ok=True, **recipe)
    print(f"best checkpoint: {out / 'yolo/weights/best.pt'}")


# ---- evaluation through the study's pipeline ------------------------------------------------------
class MidposeAdapter(nn.Module):
    """NeedleModel interface for scripts/evaluate.run_evaluation: no mask and no tail / tip heatmaps
    (constant -10 logits); the top detection's K keypoints as the ordered-shaft output (poly_*)."""

    def __init__(self, yolo_model, K: int):
        super().__init__()
        self.net, self.K = yolo_model, K
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN)[:, None, None])
        self.register_buffer("std", torch.tensor(IMAGENET_STD)[:, None, None])

    def forward(self, image, return_aux=False):
        x = (image.float() * self.std + self.mean).clamp(0, 1).contiguous()     # RGB in [0, 1], like ultralytics
        with torch.autocast("cuda", enabled=False):
            y = self.net(x)
        y = (y[0] if isinstance(y, (list, tuple)) else y).float()             # [B, 4 + 1 + 3K, anchors], input px
        B = len(y)
        conf = y[:, 4]
        best = conf.argmax(1)
        kp = y[torch.arange(B), 5:, best].view(B, self.K, 3)[..., :2]
        pts = torch.where((conf[torch.arange(B), best] >= CONF)[:, None, None], kp, torch.full_like(kp, float("nan")))
        gap = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)
        brk = torch.where(gap > 3 * gap.median(dim=1, keepdim=True).values, 10.0, -10.0)
        H, W = image.shape[-2:]
        mask, heat = image.new_full((B, 1, H, W), -10.0), image.new_full((B, 2, H, W), -10.0)
        return mask, heat, None, {"poly": {"points": [pts], "breaks": brk, "ends": None}}


def evaluate(cfg: Config, out: Path, split: str) -> None:
    from ultralytics import YOLO
    sys.path.insert(0, str(Path(__file__).parent))
    from evaluate import run_evaluation

    ckpt = Path(cfg.output_dir) / "yolo/weights/best.pt"
    device = resolve_device(cfg.device)
    net = YOLO(str(ckpt)).model.float().eval()
    print(f"loaded {ckpt}")
    model = MidposeAdapter(net, cfg.poly_points).to(device).eval()
    cfg.channels_last = False
    run_evaluation(cfg, split, ckpt, out / f"{split}_eval", out / f"{split}_sequences", figures=False, model=model)


def main():
    p = config_parser(__doc__)
    p.add_argument("mode", choices=["export", "train", "evaluate"])
    p.add_argument("--data", default="outputs/midpose_data", help="YOLO-pose dataset folder (export / train)")
    p.add_argument("--out", default=None, help="evaluate: results root (default output_dir)")
    p.add_argument("--split", default="val", choices=["val", "test"])
    a = p.parse_args()
    cfg = Config.load(a.config, a.overrides)
    for k, v in OVERRIDES.items():
        setattr(cfg, k, v)
    if a.mode == "export":
        export(cfg, Path(a.data))
    elif a.mode == "train":
        train(cfg, Path(a.data))
    else:
        evaluate(cfg, Path(a.out or cfg.output_dir), a.split)


if __name__ == "__main__":
    main()
