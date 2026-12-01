"""
SMP U-Net with a 2-channel (tail, tip) heatmap head on the decoder output and an optional
per-keypoint visibility (presence) head on the deepest encoder features.

forward() returns (mask_logits [B,1,H,W], heatmap_logits [B,2,H,W], presence_logits [B,2] or None).
"""

from __future__ import annotations

from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class KeypointHead(nn.Module):
    """
    Fully independent tail and tip branches (no shared trunk). A shared conv
    tended to encode one dominant location that both branches inherited.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 64, prior: float | None = None):
        super().__init__()

        def branch():
            return nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, 1, kernel_size=1),
            )

        self.tail_branch = branch()
        self.tip_branch = branch()
        if prior is not None:
            # start every pixel at probability `prior` (CenterNet: with a focal loss over
            # 512x512 maps, p = 0.5 everywhere would give a huge, unstable first loss)
            for b in (self.tail_branch, self.tip_branch):
                nn.init.constant_(b[-1].bias, float(torch.logit(torch.tensor(prior))))

    def forward(self, x):
        return torch.cat([self.tail_branch(x), self.tip_branch(x)], dim=1)


class PresenceHead(nn.Module):
    """
    Tail / tip visibility logits from the deepest encoder features (global average + max
    pooling, then a small MLP). Visibility is a whole-image question (is the tip in view or
    buried?), so it is decided here rather than by thresholding the heatmap peak.
    """

    def __init__(self, in_channels: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * in_channels, hidden), nn.ReLU(inplace=True),
                                 nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, f):
        return self.mlp(torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1))


class LocalPresenceHead(nn.Module):
    """
    Per-keypoint visibility from the appearance AT the predicted endpoint: a roi x roi grid
    (spacing stride_px input pixels) centred on each channel's heatmap argmax (detached) is
    bilinearly sampled from each feature map in roi_feats, flattened, joined with the peak logit,
    and combined with the globally pooled deepest features. Tail and tip have separate MLPs.
    """

    def __init__(self, deep_channels: int, roi_channels: list[int], roi: int = 5, stride_px: float = 6.0,
                 hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.roi, self.stride_px = roi, stride_px
        n_local = sum(roi_channels) * roi * roi + 1
        self.local = nn.ModuleList([nn.Sequential(nn.LayerNorm(n_local), nn.Linear(n_local, hidden),
                                                  nn.ReLU(inplace=True)) for _ in range(2)])
        self.glob = nn.Sequential(nn.Linear(2 * deep_channels, hidden), nn.ReLU(inplace=True))
        self.out = nn.ModuleList([nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1)) for _ in range(2)])

    def forward(self, deep, roi_feats, heatmap_logits):
        B, K, H, W = heatmap_logits.shape
        hl = heatmap_logits.detach().float()
        peak, idx = hl.flatten(2).max(-1)                                   # (B, K)
        y, x = (idx // W).float(), (idx % W).float()
        r = (torch.arange(self.roi, device=hl.device, dtype=torch.float32) - (self.roi - 1) / 2) * self.stride_px
        oy, ox = torch.meshgrid(r, r, indexing="ij")
        px, py = x[..., None, None] + ox, y[..., None, None] + oy          # (B, K, roi, roi), input pixels
        grid = torch.stack([(px + 0.5) / W * 2 - 1, (py + 0.5) / H * 2 - 1], -1).view(B, K * self.roi, self.roi, 2)
        loc = torch.cat([F.grid_sample(f.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                         for f in roi_feats], 1)                            # (B, C, K*roi, roi)
        C = loc.shape[1]
        loc = loc.view(B, C, K, self.roi, self.roi).permute(0, 2, 1, 3, 4).flatten(2)   # (B, K, C*roi*roi)
        g = self.glob(torch.cat([deep.mean(dim=(2, 3)), deep.amax(dim=(2, 3))], 1).float())
        return torch.cat([self.out[k](torch.cat([self.local[k](torch.cat([loc[:, k], peak[:, k:k + 1]], 1)), g], 1))
                          for k in range(K)], 1)


def _run_decoder(decoder: nn.Module, features):
    """SMP >= 0.5 decoders take a list of features; older versions take *features."""
    try:
        return decoder(features)
    except TypeError:
        return decoder(*features)


class NeedleModel(nn.Module):
    def __init__(self, encoder_name: str = "resnet34", encoder_weights: str | None = "imagenet",
                 kp_hidden_channels: int = 64, presence_head: bool = False,
                 heatmap_prior: float | None = None, prior_head: bool = False,
                 presence_head_type: str = "global", presence_roi: int = 5, presence_roi_stride_px: float = 6.0,
                 presence_dropout: float = 0.1):
        super().__init__()
        self.unet = smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights,
                             in_channels=3, classes=1, activation=None)

        # Infer decoder output channels (robust to SMP version differences)
        with torch.no_grad():
            feats = self.unet.encoder(torch.zeros(1, 3, 64, 64))
            decoder_channels = _run_decoder(self.unet.decoder, feats).shape[1]
            deepest_channels = feats[-1].shape[1]
            # encoder level at stride 8 (64x64 input -> 8x8) for the local presence head
            self._s8 = next(i for i, f in enumerate(feats) if f.shape[-1] == 8)
            s8_channels = feats[self._s8].shape[1]

        self.keypoint_head = KeypointHead(decoder_channels, kp_hidden_channels, heatmap_prior)
        if presence_head_type not in ("global", "local"):
            raise ValueError(f"presence_head_type must be global / local, got {presence_head_type!r}")
        self.presence_local = presence_head and presence_head_type == "local"
        if not presence_head:
            self.presence_head = None
        elif self.presence_local:
            self.presence_head = LocalPresenceHead(deepest_channels, [decoder_channels, s8_channels],
                                                   presence_roi, presence_roi_stride_px, dropout=presence_dropout)
        else:
            self.presence_head = PresenceHead(deepest_channels, dropout=presence_dropout)
        # student copy of the DINOv3 needle-likelihood map S_needle (distilled; no DINO at inference)
        self.prior_head = nn.Sequential(
            nn.Conv2d(decoder_channels, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1)) if prior_head else None

    def forward(self, x, return_prior: bool = False):
        """(mask, heatmap, presence) logits; with return_prior=True also the prior logits (or None)."""
        features = self.unet.encoder(x)
        decoder_out = _run_decoder(self.unet.decoder, features)
        mask_logits = self.unet.segmentation_head(decoder_out)
        heatmap_logits = self.keypoint_head(decoder_out)
        if self.presence_head is None:
            presence_logits = None
        elif self.presence_local:
            presence_logits = self.presence_head(features[-1], [decoder_out, features[self._s8]], heatmap_logits)
        else:
            presence_logits = self.presence_head(features[-1])
        if not return_prior:
            return mask_logits, heatmap_logits, presence_logits
        prior_logits = self.prior_head(decoder_out) if self.prior_head is not None else None
        return mask_logits, heatmap_logits, presence_logits, prior_logits


def build_model(cfg, pretrained: bool = True) -> nn.Module:
    """pretrained=False skips the ImageNet download (e.g. when loading a checkpoint).
    cfg.model_arch: "unet" (NeedleModel, the baseline) or "unet_necks" (model_necks.NeckNeedleModel)."""
    arch = getattr(cfg, "model_arch", "unet")
    if arch == "unet_necks":
        from .model_necks import NeckNeedleModel
        return NeckNeedleModel(encoder_name=cfg.encoder_name,
                               encoder_weights=cfg.encoder_weights if pretrained else None,
                               decoder_channels=cfg.decoder_channels, kp_hidden_channels=cfg.kp_hidden_channels,
                               presence_head=cfg.presence_head, presence_head_type=cfg.presence_head_type,
                               presence_roi=cfg.presence_roi, presence_roi_stride_px=cfg.presence_roi_stride_px,
                               heatmap_prior=0.01 if cfg.kp_loss == "focal" else None,
                               prior_head=cfg.dino_prior_head, neck_dilation=cfg.neck_dilation,
                               presence_dropout=cfg.presence_dropout)
    if arch != "unet":
        raise ValueError(f"model_arch must be unet / unet_necks, got {arch!r}")
    return NeedleModel(encoder_name=cfg.encoder_name,
                       encoder_weights=cfg.encoder_weights if pretrained else None,
                       kp_hidden_channels=cfg.kp_hidden_channels, presence_head=cfg.presence_head,
                       heatmap_prior=0.01 if cfg.kp_loss == "focal" else None,
                       prior_head=cfg.dino_prior_head, presence_head_type=cfg.presence_head_type,
                       presence_roi=cfg.presence_roi, presence_roi_stride_px=cfg.presence_roi_stride_px,
                       presence_dropout=cfg.presence_dropout)


def set_encoder_trainable(model: NeedleModel, trainable: bool) -> None:
    for p in model.unet.encoder.parameters():
        p.requires_grad = trainable


# ---- checkpoints -------------------------------------------------------------
def save_checkpoint(path: str | Path, model: nn.Module, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), **extra}, path)


def load_checkpoint(path: str | Path, model: nn.Module, map_location="cpu") -> dict:
    """
    Loads both formats: the dict written by save_checkpoint, and a bare
    state_dict (what the Colab notebook saved as best_model.pt).
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    return ckpt if isinstance(ckpt, dict) and "model" in ckpt else {}
