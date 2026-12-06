"""
SMP U-Net with a 2-channel (tail, tip) heatmap head on the decoder output and an optional
per-keypoint visibility (presence) head on the deepest encoder features. Optional ordered-shaft
heads (docs/ordered_shaft/README.md): ShaftFieldHead (dense centerline heat + tangent) and
PolylineHead (K ordered points, breaks, end types).

forward() returns (mask_logits [B,1,H,W], heatmap_logits [B,2,H,W], presence_logits [B,2] or None);
return_aux=True adds a dict {"field", "poly"} (see forward).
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


def sample_patches(feats: list, pts: torch.Tensor, H: int, W: int, roi: int, stride_px: float) -> torch.Tensor:
    """
    Bilinear samples of every feature map in feats on a roi x roi grid (spacing stride_px input
    pixels) centred on each point. pts [B,N,2] (x, y) in input pixels; feature maps of any
    resolution covering the H x W input. Returns [B, N, sum(C) * roi * roi] float32.
    """
    B, N, _ = pts.shape
    r = (torch.arange(roi, device=pts.device, dtype=torch.float32) - (roi - 1) / 2) * stride_px
    oy, ox = torch.meshgrid(r, r, indexing="ij")
    px = pts[..., 0, None, None].float() + ox
    py = pts[..., 1, None, None].float() + oy                               # [B,N,roi,roi]
    grid = torch.stack([(px + 0.5) / W * 2 - 1, (py + 0.5) / H * 2 - 1], -1).view(B, N * roi, roi, 2)
    loc = torch.cat([F.grid_sample(f.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                     for f in feats], 1)                                     # [B,C,N*roi,roi]
    C = loc.shape[1]
    return loc.view(B, C, N, roi, roi).permute(0, 2, 1, 3, 4).reshape(B, N, C * roi * roi)


def sine_pos_2d(h: int, w: int, d: int, device) -> torch.Tensor:
    """[h*w, d] fixed 2D sine/cosine position code (d/2 channels for y, d/2 for x)."""
    q = d // 4
    freq = 1.0 / (10000 ** (torch.arange(q, device=device, dtype=torch.float32) / q))
    y = torch.arange(h, device=device, dtype=torch.float32)[:, None] * freq       # [h,q]
    x = torch.arange(w, device=device, dtype=torch.float32)[:, None] * freq       # [w,q]
    ey = torch.cat([y.sin(), y.cos()], 1)[:, None, :].expand(h, w, 2 * q)
    ex = torch.cat([x.sin(), x.cos()], 1)[None, :, :].expand(h, w, 2 * q)
    return torch.cat([ey, ex], -1).reshape(h * w, 4 * q)


def mlp(cin: int, hidden: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(cin, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, cout))


class ShaftFieldHead(nn.Module):
    """
    Dense shaft fields on the decoder output: channel 0 = centerline heat logit (needle medial
    axis, visible pieces only), channels 1-2 = unnormalized tail->tip tangent (normalize to use).
    """

    def __init__(self, in_channels: int, hidden: int = 32, prior: float = 0.01):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 3, 1))
        with torch.no_grad():
            self.net[-1].bias[0] = float(torch.logit(torch.tensor(prior)))

    def forward(self, x):
        return self.net(x)


class PolylineHead(nn.Module):
    """
    Ordered visible-shaft points.

      1. K learned queries (one per position along the shaft, tail side first) attend to the
         stride-16 encoder features (1x1 projected to d, plus a 2D sine position code) in a small
         transformer decoder -> initial points (sigmoid -> input px).
      2. refine_steps times: features are sampled on a 3x3 grid (4 px spacing) around each point
         from local_feats (full-res decoder output, stride-8 encoder features, field maps), added
         to the query, and a bounded shift (tanh * max_step_px) moves the (detached) point.
      3. break logits from neighbouring query pairs; end-type logits (endpoint / occluded / border)
         for the first and last point from a 5x5 grid (6 px spacing) around it + its query + the
         mean query.

    forward() -> {"points": [K-point tensors [B,K,2] (input px), one per stage, last = final],
                  "breaks": [B,K-1] logits, "ends": [B,2,3] logits}
    """

    def __init__(self, token_channels: int, local_channels: list[int], K: int = 16, d: int = 128,
                 layers: int = 3, heads: int = 4, refine_steps: int = 2, max_step_px: float = 8.0,
                 dropout: float = 0.1, roi: int = 3, roi_stride_px: float = 4.0, end_roi: int = 5,
                 end_roi_stride_px: float = 6.0):
        super().__init__()
        self.K, self.d, self.max_step = K, d, max_step_px
        self.roi, self.roi_stride, self.end_roi, self.end_stride = roi, roi_stride_px, end_roi, end_roi_stride_px
        self.proj = nn.Conv2d(token_channels, d, 1)
        self.query = nn.Embedding(K, d)
        layer = nn.TransformerDecoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.point0 = mlp(d, d, 2)
        n_loc = sum(local_channels) * roi * roi
        self.refine = nn.ModuleList([nn.Sequential(nn.LayerNorm(n_loc + d), nn.Linear(n_loc + d, d),
                                                   nn.ReLU(inplace=True), nn.Linear(d, d))
                                     for _ in range(refine_steps)])
        self.delta = nn.ModuleList([nn.Linear(d, 2) for _ in range(refine_steps)])
        for lin in self.delta:                       # start as identity: refinement learns from zero shift
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.brk = mlp(2 * d, d, 1)
        n_end = sum(local_channels) * end_roi * end_roi + 2 * d
        self.end = nn.ModuleList([nn.Sequential(nn.LayerNorm(n_end), nn.Dropout(dropout), mlp(n_end, d, 3))
                                  for _ in range(2)])

    def forward(self, tokens: torch.Tensor, local_feats: list, H: int, W: int) -> dict:
        B = tokens.shape[0]
        mem = self.proj(tokens)
        h, w = mem.shape[-2:]
        mem = mem.flatten(2).transpose(1, 2) + sine_pos_2d(h, w, self.d, mem.device).to(mem.dtype)
        q = self.decoder(self.query.weight[None].expand(B, -1, -1).to(mem.dtype), mem)
        q = self.norm(q)
        size = torch.tensor([W, H], device=q.device, dtype=torch.float32)
        p = torch.sigmoid(self.point0(q).float()) * size                    # float32: px precision under AMP
        stages = [p]
        for refine, delta in zip(self.refine, self.delta):
            loc = sample_patches(local_feats, p.detach(), H, W, self.roi, self.roi_stride)
            q = q + refine(torch.cat([loc.to(q.dtype), q], -1))
            p = p.detach() + torch.tanh(delta(q).float()) * self.max_step
            stages.append(p)
        breaks = self.brk(torch.cat([q[:, :-1], q[:, 1:]], -1)).squeeze(-1).float()
        qm = q.mean(1)
        ends = []
        for e, k in ((0, 0), (1, self.K - 1)):
            loc = sample_patches(local_feats, p[:, k:k + 1].detach(), H, W, self.end_roi, self.end_stride)[:, 0]
            ends.append(self.end[e](torch.cat([loc.to(q.dtype), q[:, k], qm], -1)).float())
        return {"points": stages, "breaks": breaks, "ends": torch.stack(ends, 1)}


def _run_decoder(decoder: nn.Module, features):
    """SMP >= 0.5 decoders take a list of features; older versions take *features."""
    try:
        return decoder(features)
    except TypeError:
        return decoder(*features)


class NeedleModel(nn.Module):
    def __init__(self, encoder_name: str = "resnet34", encoder_weights: str | None = "imagenet",
                 kp_hidden_channels: int = 64, presence_head: bool = False,
                 heatmap_prior: float | None = None, presence_dropout: float = 0.1, shaft_fields: bool = False,
                 polyline_head: bool = False, field_hidden_channels: int = 32, poly: dict | None = None):
        super().__init__()
        self.unet = smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights,
                             in_channels=3, classes=1, activation=None)

        # Infer decoder output channels (robust to SMP version differences)
        with torch.no_grad():
            feats = self.unet.encoder(torch.zeros(1, 3, 64, 64))
            decoder_channels = _run_decoder(self.unet.decoder, feats).shape[1]
            deepest_channels = feats[-1].shape[1]
            # encoder levels at stride 8 / 16 (64x64 input -> 8x8 / 4x4) for the polyline head
            self._s8 = next(i for i, f in enumerate(feats) if f.shape[-1] == 8)
            s8_channels = feats[self._s8].shape[1]
            self._s16 = next(i for i, f in enumerate(feats) if f.shape[-1] == 4)
            s16_channels = feats[self._s16].shape[1]

        self.keypoint_head = KeypointHead(decoder_channels, kp_hidden_channels, heatmap_prior)
        self.presence_head = PresenceHead(deepest_channels, dropout=presence_dropout) if presence_head else None
        # ordered visible shaft (docs/ordered_shaft/README.md)
        self.field_head = ShaftFieldHead(decoder_channels, field_hidden_channels) if shaft_fields else None
        self.poly_head = None
        if polyline_head:
            local = [decoder_channels, s8_channels] + ([3] if shaft_fields else [])
            self.poly_head = PolylineHead(s16_channels, local, **(poly or {}))

    def forward(self, x, return_aux: bool = False):
        """
        (mask, heatmap, presence) logits; with return_aux=True (mask, heatmap, presence, aux),
        aux = {"field": [B,3,H,W] logits or None, "poly": PolylineHead output or None}.
        """
        features = self.unet.encoder(x)
        decoder_out = _run_decoder(self.unet.decoder, features)
        mask_logits = self.unet.segmentation_head(decoder_out)
        heatmap_logits = self.keypoint_head(decoder_out)
        presence_logits = self.presence_head(features[-1]) if self.presence_head is not None else None
        if not return_aux:
            return mask_logits, heatmap_logits, presence_logits
        field = self.field_head(decoder_out) if self.field_head is not None else None
        poly = None
        if self.poly_head is not None:
            local = [decoder_out, features[self._s8]]
            if field is not None:          # detached: the polyline loss does not reshape the fields
                local.append(torch.cat([torch.sigmoid(field[:, :1].float()),
                                        F.normalize(field[:, 1:].float(), dim=1)], 1).detach())
            H, W = x.shape[-2:]
            poly = self.poly_head(features[self._s16], local, H, W)
        return mask_logits, heatmap_logits, presence_logits, {"field": field, "poly": poly}


def build_model(cfg, pretrained: bool = True) -> nn.Module:
    """pretrained=False skips the ImageNet download (e.g. when loading a checkpoint)."""
    return NeedleModel(encoder_name=cfg.encoder_name,
                       encoder_weights=cfg.encoder_weights if pretrained else None,
                       kp_hidden_channels=cfg.kp_hidden_channels, presence_head=cfg.presence_head,
                       heatmap_prior=0.01 if cfg.kp_loss == "focal" else None,
                       presence_dropout=cfg.presence_dropout, shaft_fields=cfg.shaft_fields,
                       polyline_head=cfg.polyline_head, field_hidden_channels=cfg.field_hidden_channels,
                       poly=poly_kwargs(cfg))


def poly_kwargs(cfg) -> dict:
    return dict(K=cfg.poly_points, d=cfg.poly_d_model, layers=cfg.poly_layers, heads=cfg.poly_heads,
                refine_steps=cfg.poly_refine_steps, max_step_px=cfg.poly_refine_max_px,
                dropout=cfg.poly_dropout) if cfg.polyline_head else {}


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
