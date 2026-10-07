"""SMP U-Net with a 2-channel (tail, tip) heatmap head on the decoder output."""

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

    def __init__(self, in_channels: int, hidden_channels: int = 64):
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

    def forward(self, x):
        return torch.cat([self.tail_branch(x), self.tip_branch(x)], dim=1)


def _run_decoder(decoder: nn.Module, features):
    """SMP >= 0.5 decoders take a list of features; older versions take *features."""
    try:
        return decoder(features)
    except TypeError:
        return decoder(*features)


class NeedleModel(nn.Module):
    def __init__(self, encoder_name: str = "resnet34", encoder_weights: str | None = "imagenet",
                 kp_hidden_channels: int = 64):
        super().__init__()
        self.unet = smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights,
                             in_channels=3, classes=1, activation=None)

        # Infer decoder output channels (robust to SMP version differences)
        with torch.no_grad():
            feats = self.unet.encoder(torch.zeros(1, 3, 64, 64))
            decoder_channels = _run_decoder(self.unet.decoder, feats).shape[1]

        self.keypoint_head = KeypointHead(decoder_channels, kp_hidden_channels)

    def forward(self, x):
        features = self.unet.encoder(x)
        decoder_out = _run_decoder(self.unet.decoder, features)
        mask_logits = self.unet.segmentation_head(decoder_out)
        heatmap_logits = self.keypoint_head(decoder_out)
        return mask_logits, heatmap_logits


def build_model(cfg, pretrained: bool = True) -> NeedleModel:
    """pretrained=False skips the ImageNet download (e.g. when loading a checkpoint)."""
    return NeedleModel(encoder_name=cfg.encoder_name,
                       encoder_weights=cfg.encoder_weights if pretrained else None,
                       kp_hidden_channels=cfg.kp_hidden_channels)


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
