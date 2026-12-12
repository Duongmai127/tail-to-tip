"""
External baselines 3-4: transformer segmenters trained on nnU-Net's classes, followed by the repo's mask +
tail / tip post-processing (like scripts/baseline_nnunet.py).

  --arch transunet  TransUNet (Chen et al., 2021): R50-ViT-B/16 hybrid encoder with ImageNet-21k weights
                (timm vit_base_r50_s16_224.orig_in21k, the weights TransUNet uses; position embeddings resized
                to the 48 x 48 tokens of the 768-px input), cascaded upsampler with skips from the ResNet stages
                (stride 8 / 4 / 2) to full resolution. Batch 8, AdamW lr 1e-4.
  --arch sam    SAM ViT-B (Kirillov et al., ICCV 2023; facebook/sam-vit-base), prompt-free and fine-tuned as in
                SAMed (Zhang & Liu, 2023): image encoder frozen with LoRA (rank 4) on the query and value
                projections, prompt encoder frozen and given no prompt, mask decoder trained. Its three
                multimask outputs are the three classes. Input upsampled 768 -> 1024 (SAM's size), the
                256 x 256 masks upsampled to 768. Batch 8, AdamW lr 5e-4 (--grad-ckpt if memory is short).

Targets (3 sigmoid channels): needle = the mask; tail / tip = a disk of radius kp_tol_px (at img_size) where the
keypoint is visible, as in baseline_nnunet.py's labels. Trained on the repo's dataset, augmentation and frames
(train_json, frame_stride) for cfg.epochs epochs; loss = BCE + soft Dice per channel; 1 epoch linear warm-up,
then cosine decay. Checkpoint: best mean val Dice of the three channels (threshold 0.5).

Evaluation: needle logit -> mask, tail / tip logits -> heatmaps, then the same visibility rule (peak > 0.3,
5-frame majority) and post-processing as every mask method -> compare as transunet:post / sam:post.

    python scripts/baseline_seg.py train    --arch transunet --config cfg.yaml --set output_dir=outputs/polyline/transunet_s29 seed=29
    python scripts/baseline_seg.py evaluate --arch transunet --config cfg.yaml --out outputs/polyline/transunet_s29 --split test \
        --set output_dir=outputs/polyline/transunet_s29 presence_source=heatmap presence_thresh=0.3 \
              visibility_smoothing=majority majority_window=5
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from curved_needle_tracking.config import Config, config_parser, resolve_device, seed_everything
from curved_needle_tracking.dataset import build_dataset, build_loader

OVERRIDES = dict(shaft_fields=False, polyline_head=False, post_decode=True)
ARCH = {"transunet": dict(lr=1e-4, batch=8), "sam": dict(lr=5e-4, batch=8)}
SAM_ID, SAM_SIZE, LORA_RANK = "facebook/sam-vit-base", 1024, 4
TRANSUNET_ID = "vit_base_r50_s16_224.orig_in21k"


# ---- models ---------------------------------------------------------------------------------------------
def conv_bn(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TransUNet(nn.Module):
    """TransUNet (R50-ViT-B/16): ResNet-50 stages (stride 2 / 4 / 8 skips, stride 16 features) -> 1x1 patch
    embedding -> 12 ViT-B blocks -> cascaded upsampler (256 / 128 / 64 / 16 channels) -> 3 output channels."""

    def __init__(self, img_size: int, pretrained: bool = True, n_out: int = 3):
        super().__init__()
        import timm
        self.vit = timm.create_model(TRANSUNET_ID if pretrained else TRANSUNET_ID.split(".")[0],
                                     pretrained=pretrained, img_size=img_size, num_classes=0)
        self.conv_more = conv_bn(768, 512)
        self.dec = nn.ModuleList(nn.Sequential(conv_bn(cin + skip, cout), conv_bn(cout, cout)) for cin, skip, cout in
                                 ((512, 512, 256), (256, 256, 128), (128, 64, 64), (64, 0, 16)))
        self.head = nn.Conv2d(16, n_out, 3, padding=1)

    def forward(self, x):
        v, bb = self.vit, self.vit.patch_embed.backbone
        s2 = bb.stem.norm(bb.stem.conv(x))                      # stride 2, 64 ch
        s4 = bb.stages[0](bb.stem.pool(s2))                     # stride 4, 256 ch
        s8 = bb.stages[1](s4)                                   # stride 8, 512 ch
        f = v.patch_embed.proj(bb.stages[2](s8))                # stride 16, 768 ch
        h, w = f.shape[-2:]
        t = f.flatten(2).transpose(1, 2) + v.pos_embed[:, v.num_prefix_tokens:]   # no class token, as in TransUNet
        t = v.norm(v.blocks(v.norm_pre(t)))
        y = self.conv_more(t.transpose(1, 2).reshape(len(x), -1, h, w))
        for blk, skip in zip(self.dec, (s8, s4, s2, None)):
            y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
            y = blk(y if skip is None else torch.cat([y, skip], 1))
        return self.head(y)


class LoRAqv(nn.Module):
    """SAMed's LoRA on a fused qkv projection: low-rank updates of the query and value parts only."""

    def __init__(self, qkv: nn.Linear, r: int = LORA_RANK):
        super().__init__()
        self.qkv, d = qkv, qkv.in_features
        self.aq, self.bq = nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False)
        self.av, self.bv = nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False)
        for a, b in ((self.aq, self.bq), (self.av, self.bv)):
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)                  # starts as the pretrained projection

    def forward(self, x):
        dq, dv = self.bq(self.aq(x)), self.bv(self.av(x))
        return self.qkv(x) + torch.cat([dq, torch.zeros_like(dq), dv], -1)


class SamSeg(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.sam = sam
        for p in sam.parameters():
            p.requires_grad_(False)
        for layer in sam.vision_encoder.layers:
            layer.attn.qkv = LoRAqv(layer.attn.qkv)   # new LoRA weights are trainable
        for p in sam.mask_decoder.parameters():
            p.requires_grad_(True)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.interpolate(x, size=(SAM_SIZE, SAM_SIZE), mode="bilinear", align_corners=False)
        m = self.sam(pixel_values=x, multimask_output=True).pred_masks[:, 0]     # [B, 3, 256, 256], no prompt
        return F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)


def build(arch: str, img_size: int, sam_config: dict | None = None, grad_ckpt: bool = False,
          pretrained: bool = True) -> nn.Module:
    if arch == "transunet":
        return TransUNet(img_size, pretrained=pretrained)
    from transformers import SamConfig, SamModel
    sam = SamModel(SamConfig(**sam_config)) if sam_config else SamModel.from_pretrained(SAM_ID)
    if grad_ckpt:                                 # less memory, ~30 % slower; same results
        sam.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return SamSeg(sam)


# ---- targets / loss -------------------------------------------------------------------------------------
def targets(batch, img_size: int, radius, device) -> torch.Tensor:
    """[B, 3, H, W]: needle mask, tail disk, tip disk (visible keypoints only)."""
    mask = batch["mask"].to(device)
    B, _, H, W = mask.shape
    ys = torch.arange(H, device=device, dtype=torch.float32)[:, None]
    xs = torch.arange(W, device=device, dtype=torch.float32)[None, :]
    kp, valid = batch["keypoints"].to(device).view(B, 2, 2) * img_size, batch["kp_valid"].to(device)
    disks = []
    for k in range(2):
        d2 = (xs - kp[:, k, 0, None, None]) ** 2 + (ys - kp[:, k, 1, None, None]) ** 2
        disks.append(((d2 <= radius[k] ** 2) & (valid[:, k, None, None] > 0.5)).float())
    return torch.cat([mask, torch.stack(disks, 1)], 1)


def loss_fn(logits, t):
    bce = F.binary_cross_entropy_with_logits(logits, t)
    p = torch.sigmoid(logits)
    inter, denom = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    return bce + (1 - (2 * inter + 1) / (denom + 1)).mean()


# ---- training -------------------------------------------------------------------------------------------
def train(cfg: Config, arch: str, lr: float, grad_ckpt: bool = False) -> None:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = cfg.amp and device.type == "cuda"
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.yaml")
    tl = build_loader(cfg, build_dataset(cfg, "train", frame_stride=cfg.frame_stride), shuffle=True)
    vl = build_loader(cfg, build_dataset(cfg, "val", frame_stride=cfg.frame_stride), shuffle=False)
    radius = [max(1, round(r * cfg.img_size / cfg.metric_ref_size)) for r in cfg.kp_tol_px]
    torch.backends.cudnn.benchmark = True
    net = build(arch, cfg.img_size, grad_ckpt=grad_ckpt).to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    print(f"{arch}: {sum(p.numel() for p in params) / 1e6:.1f} M trainable / "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M; batch {cfg.batch_size}, lr {lr:g}; "
          f"device={device} train {len(tl.dataset)} val {len(vl.dataset)} frames -> {out}", flush=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    total, warm = cfg.epochs * len(tl), len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    hist, best = out / "history.csv", -1.0
    hist.unlink(missing_ok=True)
    for epoch in range(cfg.epochs):
        t0, logs = time.time(), {}
        for phase, loader in (("train", tl), ("val", vl)):
            net.train(phase == "train")
            loss_sum, n = 0.0, 0
            inter, denom = torch.zeros(3, device=device), torch.zeros(3, device=device)
            for batch in tqdm(loader, desc=phase, leave=False):
                img = batch["image"].to(device, non_blocking=True)
                t = targets(batch, cfg.img_size, radius, device)
                with torch.set_grad_enabled(phase == "train"), torch.autocast("cuda", enabled=use_amp):
                    logits = net(img)
                loss = loss_fn(logits.float(), t)
                if phase == "train":
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                else:
                    pb = (logits.float() > 0).float()
                    inter += (pb * t).sum((0, 2, 3))
                    denom += (pb + t).sum((0, 2, 3))
                loss_sum, n = loss_sum + loss.item(), n + 1
            logs[f"{phase}_loss"] = loss_sum / max(n, 1)
        dice = (2 * inter / denom.clamp(min=1)).tolist()
        logs.update(val_dice_needle=dice[0], val_dice_tail=dice[1], val_dice_tip=dice[2], val_dice_mean=sum(dice) / 3)
        lr_now = opt.param_groups[0]["lr"]
        print(f"epoch {epoch} lr {lr_now:.2e} train_loss {logs['train_loss']:.4f} val_loss {logs['val_loss']:.4f} "
              f"val Dice needle/tail/tip {dice[0]:.3f}/{dice[1]:.3f}/{dice[2]:.3f} ({time.time() - t0:.0f} s)",
              flush=True)
        row = {"epoch": epoch, "lr": lr_now, **logs}
        with open(hist, "a", newline="") as f:
            wr = csv.DictWriter(f, list(row))
            if epoch == 0:
                wr.writeheader()
            wr.writerow(row)
        state = {k: v for k, v in net.state_dict().items()}
        ckpt = {"arch": arch, "model": state, "epoch": epoch, "val_dice_mean": logs["val_dice_mean"],
                "sam_config": net.sam.config.to_dict() if arch == "sam" else None}
        torch.save(ckpt, out / "last_model.pt")
        if logs["val_dice_mean"] > best:
            best = logs["val_dice_mean"]
            torch.save(ckpt, out / "best_model.pt")
            print(f"  new best (val mean Dice {best:.3f})", flush=True)


# ---- evaluation -----------------------------------------------------------------------------------------
class SegAdapter(nn.Module):
    """NeedleModel interface for scripts/evaluate.run_evaluation: needle logit -> mask, tail / tip logits ->
    heatmaps, no presence head (visibility from the heatmap peak, as for nnU-Net)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, return_aux=False):
        with torch.autocast("cuda", enabled=False):
            logits = self.net(image.float()).float()
        out = (logits[:, :1], logits[:, 1:3], None)
        return (*out, {}) if return_aux else out


def evaluate(cfg: Config, arch: str, out: Path, split: str) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from evaluate import run_evaluation

    device = resolve_device(cfg.device)
    path = Path(cfg.output_dir) / "best_model.pt"
    ck = torch.load(path, map_location="cpu")
    assert ck["arch"] == arch, f"{path} is {ck['arch']}, not {arch}"
    net = build(arch, cfg.img_size, ck.get("sam_config"), pretrained=False)
    net.load_state_dict(ck["model"])
    print(f"loaded {path} (epoch {ck['epoch']}, val mean Dice {ck['val_dice_mean']:.3f})")
    run_evaluation(cfg, split, path, out / f"{split}_eval", out / f"{split}_sequences", figures=False,
                   model=SegAdapter(net).to(device).eval())


def main():
    p = config_parser(__doc__)
    p.add_argument("mode", choices=["train", "evaluate"])
    p.add_argument("--arch", required=True, choices=list(ARCH))
    p.add_argument("--lr", type=float, default=None, help="default: per arch (transunet 1e-4, sam 5e-4)")
    p.add_argument("--batch-size", type=int, default=None, help="default: per arch (transunet 8, sam 8)")
    p.add_argument("--grad-ckpt", action="store_true", help="train: gradient checkpointing in SAM's encoder (memory)")
    p.add_argument("--out", default=None, help="evaluate: results root (default output_dir)")
    p.add_argument("--split", default="val", choices=["val", "test"])
    a = p.parse_args()
    cfg = Config.load(a.config, a.overrides)
    for k, v in OVERRIDES.items():
        setattr(cfg, k, v)
    cfg.batch_size = a.batch_size or ARCH[a.arch]["batch"]
    if a.mode == "train":
        train(cfg, a.arch, a.lr or ARCH[a.arch]["lr"], a.grad_ckpt)
    else:
        evaluate(cfg, a.arch, Path(a.out or cfg.output_dir), a.split)


if __name__ == "__main__":
    main()
