"""
Needle model with task-specific decoder necks (cfg.model_arch = "unet_necks").

Same ResNet-34 encoder and U-Net decoder as model.NeedleModel, with three changes:

  1. Wider last decoder stage: cfg.decoder_channels, default (256, 128, 64, 32, 32) instead of
     SMP's (256, 128, 64, 32, 16), so the full-resolution features are not squeezed into 16 channels.
  2. The decoder output is split into two lightweight residual necks before the heads:
       region neck   dec_seg = ResBlock(dec)                         -> mask head, DINO prior head
                     (both answer "needle vs background": tissue, stent, thread)
       endpoint neck dec_kp  = DilatedResBlock([dec, sigmoid(mask).detach()]) -> tail / tip heatmaps
                     (the detached mask gives explicit shaft-boundary context without letting
                      keypoint gradients reach the mask logits through that input)
  3. Visibility (presence) head conditioned on the predicted peaks: a roi x roi grid (default 7x7)
     around each heatmap argmax is sampled from dec_kp (stride 1) and the stride-8 encoder
     features, joined with the peak logit and the pooled deepest encoder features
     (model.LocalPresenceHead).

forward() has the same signature and outputs as NeedleModel, so training / evaluation code is shared.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from .model import KeypointHead, LocalPresenceHead, PresenceHead, _run_decoder


def conv_bn_relu(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    """conv3x3 (dilation d1) -> conv3x3 (dilation d2) + (1x1-projected) identity, ReLU."""

    def __init__(self, cin: int, cout: int, dilations: tuple[int, int] = (1, 1)):
        super().__init__()
        self.body = nn.Sequential(
            conv_bn_relu(cin, cout, dilations[0]),
            nn.Conv2d(cout, cout, 3, padding=dilations[1], dilation=dilations[1], bias=False),
            nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False),
                                                                    nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class NeckNeedleModel(nn.Module):
    def __init__(self, encoder_name: str = "resnet34", encoder_weights: str | None = "imagenet",
                 decoder_channels=(256, 128, 64, 32, 32), kp_hidden_channels: int = 64,
                 presence_head: bool = True, presence_head_type: str = "local", presence_roi: int = 7,
                 presence_roi_stride_px: float = 4.0, heatmap_prior: float | None = None,
                 prior_head: bool = False, neck_dilation: int = 2, presence_dropout: float = 0.1):
        super().__init__()
        self.unet = smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=3,
                             classes=1, activation=None, decoder_channels=tuple(decoder_channels))
        self.unet.segmentation_head = nn.Identity()          # replaced by mask_head on the region neck
        with torch.no_grad():
            feats = self.unet.encoder(torch.zeros(1, 3, 64, 64))
            c = _run_decoder(self.unet.decoder, feats).shape[1]
            deepest = feats[-1].shape[1]
            self._s8 = next(i for i, f in enumerate(feats) if f.shape[-1] == 8)    # stride-8 level
            s8_channels = feats[self._s8].shape[1]

        self.region_neck = ResBlock(c, c)
        self.mask_head = nn.Conv2d(c, 1, 3, padding=1)
        self.endpoint_neck = ResBlock(c + 1, c, dilations=(1, neck_dilation))
        self.keypoint_head = KeypointHead(c, kp_hidden_channels, heatmap_prior)
        self.prior_head = nn.Sequential(conv_bn_relu(c, 32), nn.Conv2d(32, 1, 1)) if prior_head else None

        if presence_head_type not in ("global", "local"):
            raise ValueError(f"presence_head_type must be global / local, got {presence_head_type!r}")
        self.presence_local = presence_head and presence_head_type == "local"
        if not presence_head:
            self.presence_head = None
        elif self.presence_local:
            self.presence_head = LocalPresenceHead(deepest, [c, s8_channels], presence_roi, presence_roi_stride_px,
                                                   dropout=presence_dropout)
        else:
            self.presence_head = PresenceHead(deepest, dropout=presence_dropout)

    def forward(self, x, return_prior: bool = False):
        """(mask, heatmap, presence) logits; with return_prior=True also the prior logits (or None)."""
        features = self.unet.encoder(x)
        dec = _run_decoder(self.unet.decoder, features)
        dec_seg = self.region_neck(dec)
        mask_logits = self.mask_head(dec_seg)
        dec_kp = self.endpoint_neck(torch.cat([dec, torch.sigmoid(mask_logits).detach().to(dec.dtype)], 1))
        heatmap_logits = self.keypoint_head(dec_kp)
        if self.presence_head is None:
            presence_logits = None
        elif self.presence_local:
            presence_logits = self.presence_head(features[-1], [dec_kp, features[self._s8]], heatmap_logits)
        else:
            presence_logits = self.presence_head(features[-1])
        if not return_prior:
            return mask_logits, heatmap_logits, presence_logits
        prior_logits = self.prior_head(dec_seg) if self.prior_head is not None else None
        return mask_logits, heatmap_logits, presence_logits, prior_logits
