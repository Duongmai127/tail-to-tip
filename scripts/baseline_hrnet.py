"""
External baseline 2: the ordered visible shaft as K fixed keypoints, pose-estimation style.

HRNet-W32 (timm, ImageNet weights) + an HRNetV2 head (all four branches upsampled to stride 4,
concatenated, 1x1 convs) -> K = poly_points heatmaps at stride 4. Point k is the k-th of the K
ordered GT points of the study (tail side -> tip side, spread over the visible pieces). Trained with
MSE to gaussians (sigma 2 heatmap px; pixels weighted 1 + 9 x target, because a point covers < 0.1 %
of a 192 x 192 map) on the repo's dataset and augmentation; frames without a visible needle have
all-zero targets. Decoding: argmax + quarter-pixel shift towards the higher
neighbour. There is no break or end-type output: a break is put between consecutive points more
than 3x the median spacing apart, and end types are not scored.

    python scripts/baseline_hrnet.py train    --config cfg.yaml --set output_dir=outputs/polyline/hrnet_s29 seed=29
    python scripts/baseline_hrnet.py evaluate --config outputs/polyline/hrnet_s29/config.yaml --out outputs/polyline/hrnet_s29 \
        --set presence_source=heatmap presence_thresh=0.3 visibility_smoothing=majority majority_window=5 \
              val_json=splits/final_pieces/val.json

evaluate writes val_eval/ and val_sequences/ like scripts/evaluate.py; only the poly_* (ordered shaft)
columns are meaningful (no mask, no tail / tip heatmaps), so compare it as hrnet:poly.
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from curved_needle_tracking.config import Config, config_parser, resolve_device, seed_everything
from curved_needle_tracking.dataset import build_dataset, build_loader

STRIDE, SIGMA = 4, 2.0
OVERRIDES = dict(shaft_fields=False, polyline_head=True, post_decode=False, false_end_weight=0.0)


class PoseHRNet(nn.Module):
    def __init__(self, K: int, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model("hrnet_w32", pretrained=pretrained, features_only=True,
                                          feature_location="", out_indices=(1, 2, 3, 4))
        c = sum(self.backbone.feature_info.channels())
        self.head = nn.Sequential(nn.Conv2d(c, c, 1), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.Conv2d(c, K, 1))

    def forward(self, x):
        f = self.backbone(x)
        size = f[0].shape[-2:]
        f = torch.cat([f[0]] + [F.interpolate(t, size, mode="bilinear", align_corners=False) for t in f[1:]], 1)
        return self.head(f)                                   # [B, K, H/4, W/4]


def render(points, valid, h, w):
    """GT heatmaps [B,K,h,w] from points [B,K,2] (input px); all zero where valid == 0."""
    ys = torch.arange(h, device=points.device, dtype=torch.float32)[:, None]
    xs = torch.arange(w, device=points.device, dtype=torch.float32)[None, :]
    p = points.float() / STRIDE
    d2 = (xs - p[..., 0, None, None]) ** 2 + (ys - p[..., 1, None, None]) ** 2
    return torch.exp(-d2 / (2 * SIGMA ** 2)) * valid.float()[:, None, None, None]


def decode(hm):
    """heatmaps [B,K,h,w] -> points [B,K,2] (input px), break logits [B,K-1] (+10 = break)."""
    B, K, h, w = hm.shape
    idx = hm.flatten(2).argmax(-1)
    y, x = (idx // w), (idx % w)
    flat = hm.flatten(2)
    g = lambda yy, xx: flat.gather(2, (yy.clamp(0, h - 1) * w + xx.clamp(0, w - 1)).unsqueeze(-1)).squeeze(-1)
    dx = 0.25 * torch.sign(g(y, x + 1) - g(y, x - 1))
    dy = 0.25 * torch.sign(g(y + 1, x) - g(y - 1, x))
    # render() puts input point p at heatmap coordinate p / STRIDE, so heatmap pixel j is input px STRIDE * j
    pts = torch.stack([(x.float() + dx) * STRIDE, (y.float() + dy) * STRIDE], -1)
    gap = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)
    brk = gap > 3 * gap.median(dim=1, keepdim=True).values
    return pts, torch.where(brk, 10.0, -10.0)


def point_error(pts, gt, valid):
    """Mean distance to the GT points (the better of both orders), px at img_size, over valid frames."""
    fwd = (pts - gt).norm(dim=-1).mean(1)
    rev = (pts.flip(1) - gt).norm(dim=-1).mean(1)
    e = torch.minimum(fwd, rev)[valid > 0.5]
    return e.sum().item(), len(e)


def train(cfg: Config) -> None:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = cfg.amp and device.type == "cuda"
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.yaml")
    tl = build_loader(cfg, build_dataset(cfg, "train", frame_stride=cfg.frame_stride, poly_targets=True), shuffle=True)
    vl = build_loader(cfg, build_dataset(cfg, "val", frame_stride=cfg.frame_stride, poly_targets=True), shuffle=False)
    print(f"device={device} train {len(tl.dataset)} val {len(vl.dataset)} frames -> {out}")
    torch.backends.cudnn.benchmark = True
    model = PoseHRNet(cfg.poly_points).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    hist, best = out / "history.csv", math.inf
    hist.unlink(missing_ok=True)
    for epoch in range(cfg.epochs):
        t0, logs = time.time(), {}
        for phase, loader in (("train", tl), ("val", vl)):
            model.train(phase == "train")
            loss_sum, n, err, m = 0.0, 0, 0.0, 0
            for batch in tqdm(loader, desc=phase, leave=False):
                img = batch["image"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
                pts, val = batch["poly_points"].to(device), batch["poly_valid"].to(device)
                with torch.set_grad_enabled(phase == "train"), torch.autocast("cuda", enabled=use_amp):
                    hm = model(img)
                    tgt = render(pts, val, *hm.shape[-2:])
                    loss = ((hm.float() - tgt) ** 2 * (1 + 9 * tgt)).mean()
                if phase == "train":
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    e, k = point_error(decode(hm.float())[0], pts, val)
                    err, m = err + e, m + k
                loss_sum, n = loss_sum + loss.item(), n + 1
            logs[f"{phase}_loss"] = loss_sum / max(n, 1)
        logs["val_point_err_px"] = err / max(m, 1) * cfg.metric_ref_size / cfg.img_size
        lr = opt.param_groups[0]["lr"]
        sched.step()
        print(f"epoch {epoch} lr {lr:.2e} train_loss {logs['train_loss']:.6f} val_loss {logs['val_loss']:.6f} "
              f"val_point_err {logs['val_point_err_px']:.2f} px ({time.time() - t0:.0f} s)", flush=True)
        row = {"epoch": epoch, "lr": lr, **logs}
        with open(hist, "a", newline="") as f:
            wr = csv.DictWriter(f, list(row))
            if epoch == 0:
                wr.writeheader()
            wr.writerow(row)
        ckpt = {"model": model.state_dict(), "epoch": epoch, "val_point_err_px": logs["val_point_err_px"]}
        torch.save(ckpt, out / "last_model.pt")
        if logs["val_point_err_px"] < best:
            best = logs["val_point_err_px"]
            torch.save(ckpt, out / "best_model.pt")
            print(f"  new best (val point error {best:.2f} px)")


class PoseAdapter(nn.Module):
    """NeedleModel interface for scripts/evaluate.run_evaluation: no mask and no tail / tip heatmaps
    (constant -10 logits), the K points as the ordered-shaft output (poly_*)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, return_aux=False):
        with torch.autocast("cuda", enabled=False):
            hm = self.net(image.contiguous(memory_format=torch.channels_last)).float()
        pts, brk = decode(hm)
        B, _, H, W = image.shape
        mask, heat = image.new_full((B, 1, H, W), -10.0), image.new_full((B, 2, H, W), -10.0)
        return mask, heat, None, {"poly": {"points": [pts], "breaks": brk, "ends": None}}


def evaluate(cfg: Config, out: Path, split: str) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from evaluate import run_evaluation

    device = resolve_device(cfg.device)
    net = PoseHRNet(cfg.poly_points, pretrained=False)
    ck = torch.load(Path(cfg.output_dir) / "best_model.pt", map_location="cpu")
    net.load_state_dict(ck["model"])
    print(f"loaded best_model.pt (epoch {ck['epoch']}, val point error {ck['val_point_err_px']:.2f} px)")
    model = PoseAdapter(net).to(device).eval()
    run_evaluation(cfg, split, Path(cfg.output_dir) / "best_model.pt", out / f"{split}_eval", out / f"{split}_sequences",
                   figures=False, model=model)


def main():
    p = config_parser(__doc__)
    p.add_argument("mode", choices=["train", "evaluate"])
    p.add_argument("--out", default=None, help="evaluate: results root (default output_dir)")
    p.add_argument("--split", default="val", choices=["val", "test"])
    a = p.parse_args()
    cfg = Config.load(a.config, a.overrides)
    for k, v in OVERRIDES.items():
        setattr(cfg, k, v)
    if a.mode == "train":
        train(cfg)
    else:
        evaluate(cfg, Path(a.out or cfg.output_dir), a.split)


if __name__ == "__main__":
    main()
