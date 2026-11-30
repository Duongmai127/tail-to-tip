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

    def __init__(self, in_channels: int, hidden: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * in_channels, hidden), nn.ReLU(inplace=True),
                                 nn.Dropout(0.1), nn.Linear(hidden, 2))

    def forward(self, f):
        return self.mlp(torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1))


def _run_decoder(decoder: nn.Module, features):
    """SMP >= 0.5 decoders take a list of features; older versions take *features."""
    try:
        return decoder(features)
    except TypeError:
        return decoder(*features)


class NeedleModel(nn.Module):
    def __init__(self, encoder_name: str = "resnet34", encoder_weights: str | None = "imagenet",
                 kp_hidden_channels: int = 64, presence_head: bool = False,
                 heatmap_prior: float | None = None):
        super().__init__()
        self.unet = smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights,
                             in_channels=3, classes=1, activation=None)

        # Infer decoder output channels (robust to SMP version differences)
        with torch.no_grad():
            feats = self.unet.encoder(torch.zeros(1, 3, 64, 64))
            decoder_channels = _run_decoder(self.unet.decoder, feats).shape[1]
            deepest_channels = feats[-1].shape[1]

        self.keypoint_head = KeypointHead(decoder_channels, kp_hidden_channels, heatmap_prior)
        self.presence_head = PresenceHead(deepest_channels) if presence_head else None

    def forward(self, x):
        features = self.unet.encoder(x)
        decoder_out = _run_decoder(self.unet.decoder, features)
        mask_logits = self.unet.segmentation_head(decoder_out)
        heatmap_logits = self.keypoint_head(decoder_out)
        presence_logits = self.presence_head(features[-1]) if self.presence_head is not None else None
        return mask_logits, heatmap_logits, presence_logits


def build_model(cfg, pretrained: bool = True) -> NeedleModel:
    """pretrained=False skips the ImageNet download (e.g. when loading a checkpoint)."""
    return NeedleModel(encoder_name=cfg.encoder_name,
                       encoder_weights=cfg.encoder_weights if pretrained else None,
                       kp_hidden_channels=cfg.kp_hidden_channels, presence_head=cfg.presence_head,
                       heatmap_prior=0.01 if cfg.kp_loss == "focal" else None)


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
