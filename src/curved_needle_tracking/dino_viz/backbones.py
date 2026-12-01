"""
DINOv3 ViT-L/16 (Hugging Face transformers) and DINOv2 ViT-L/14 + registers (torch.hub) wrappers.

Both return, for one image:
  feats[layer]  (gh*gw, C) patch tokens of block `layer` (1-based), CLS / register tokens dropped,
                optionally passed through the final LayerNorm
  attn_logits   a callable that recomputes the LAST block's softmax attention for chosen query
                tokens from the q / k projections (both models run fused attention: SDPA in
                transformers, xFormers / SDPA in dinov2, so the weights are never materialised).

Token layout (checked at load time from shapes): [CLS, R registers, patches row-major].
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import DinoVizConfig
from .data import coverage_grid, input_size, patch_labels, read_frame_rgb, read_mask, NEEDLE

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

PATCH = {"dinov3_vitl16": 16, "dinov2_vitl14_reg": 14}


@dataclass
class Output:
    feats: dict[int, torch.Tensor]        # layer -> (N, C) float32, not normalised
    attn_in: torch.Tensor                 # (1, T, C) input of the last attention module
    attn_extra: object                    # position embeddings (DINOv3) or None


class Backbone:
    def __init__(self, name: str, device: torch.device, apply_final_norm: bool = True):
        self.name = name
        self.patch = PATCH[name]
        self.device = device
        self.apply_final_norm = apply_final_norm
        self._captured: dict = {}
        if name == "dinov3_vitl16":
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(
                "facebook/dinov3-vitl16-pretrain-lvd1689m", attn_implementation="sdpa").to(device).eval()
            self.n_blocks = self.model.config.num_hidden_layers
            self.n_reg = self.model.config.num_register_tokens
            self.n_heads = self.model.config.num_attention_heads
            last = self.model.model.layer[-1].attention
            last.register_forward_hook(self._hook_v3, with_kwargs=True)
            self.final_norm = self.model.norm
        elif name == "dinov2_vitl14_reg":
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg",
                                        trust_repo=True, verbose=False).to(device).eval()
            self.n_blocks = len(self.model.blocks)
            self.n_reg = self.model.num_register_tokens
            self.n_heads = self.model.blocks[-1].attn.num_heads
            self.model.blocks[-1].attn.register_forward_pre_hook(self._hook_v2)
            self.final_norm = self.model.norm
        else:
            raise ValueError(name)
        self.n_prefix = 1 + self.n_reg

    # hooks only stash the attention input; logits are recomputed on demand for the query rows
    def _hook_v3(self, module, args, kwargs, output):
        self._captured["x"] = (args[0] if args else kwargs["hidden_states"]).detach()
        self._captured["pos"] = kwargs.get("position_embeddings")

    def _hook_v2(self, module, args):
        self._captured["x"] = args[0].detach()

    def default_layers(self, n: int) -> list[int]:
        return sorted({int(round(x)) for x in np.linspace(self.n_blocks / n, self.n_blocks, n)})

    @torch.no_grad()
    def forward(self, img: torch.Tensor, layers: list[int], amp: bool = False) -> Output:
        """img: (1, 3, H, W) normalised. Returns patch tokens for the requested 1-based layers."""
        gh, gw = img.shape[-2] // self.patch, img.shape[-1] // self.patch
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp and img.is_cuda else torch.autocast("cpu", enabled=False)
        self._captured.clear()
        with ctx:
            if self.name == "dinov3_vitl16":
                out = self.model(pixel_values=img, output_hidden_states=True)
                hs = out.hidden_states                                   # [embeddings, block1, ..., blockL]
                assert len(hs) == self.n_blocks + 1
                feats = {}
                for l in layers:
                    t = self.final_norm(hs[l]) if self.apply_final_norm else hs[l]
                    assert t.shape[1] == self.n_prefix + gh * gw, (t.shape, self.n_prefix, gh, gw)
                    feats[l] = t[0, self.n_prefix:].float()
            else:
                # runs every block (so the last-block hook fires) and drops CLS + registers itself
                outs = self.model.get_intermediate_layers(img, n=[l - 1 for l in layers],
                                                          reshape=False, norm=self.apply_final_norm)
                feats = {}
                for l, t in zip(layers, outs):
                    assert t.shape[1] == gh * gw, (t.shape, gh, gw)
                    feats[l] = t[0].float()
        assert "x" in self._captured, "last attention block did not run"
        return Output(feats, self._captured["x"], self._captured.get("pos"))

    @torch.no_grad()
    def last_attention(self, o: Output, query_tokens: torch.Tensor) -> torch.Tensor:
        """Softmax attention of the last block, rows = query_tokens (token indices incl. prefix):
        returns (heads, len(query_tokens), T) float32."""
        x = o.attn_in.float()
        if self.name == "dinov3_vitl16":
            from transformers.models.dinov3_vit.modeling_dinov3_vit import apply_rotary_pos_emb
            att = self.model.model.layer[-1].attention
            B, T, C = x.shape
            hd = C // att.num_heads
            q = att.q_proj(x).view(B, T, att.num_heads, hd).transpose(1, 2)
            k = att.k_proj(x).view(B, T, att.num_heads, hd).transpose(1, 2)
            cos, sin = o.attn_extra
            q, k = apply_rotary_pos_emb(q, k, cos.float(), sin.float())
            scale = att.scaling
        else:
            att = self.model.blocks[-1].attn
            B, T, C = x.shape
            qkv = att.qkv(x).reshape(B, T, 3, att.num_heads, C // att.num_heads).permute(2, 0, 3, 1, 4)
            q, k = qkv[0], qkv[1]
            scale = att.scale
        logits = (q[0][:, query_tokens] * scale) @ k[0].transpose(-1, -2)     # (H, Q, T)
        return logits.softmax(-1)


def preprocess(rgb: np.ndarray, size: tuple[int, int], device) -> torch.Tensor:
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255)
    t = F.interpolate(t, size=size, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    return ((t - MEAN) / STD).to(device)


def frame_dir(cfg: DinoVizConfig, model: str, vkey: str, frame_id: str) -> Path:
    return cfg.cache_dir(model) / vkey / str(frame_id)


def extract(cfg: DinoVizConfig, model_name: str, frames, device, overwrite: bool = False) -> list[dict]:
    """Cache L2-normalised fp16 patch tokens per frame / layer + coverage + last-layer attention."""
    bb = Backbone(model_name, device, cfg.apply_final_norm)
    layers = cfg.layers.get(model_name) or bb.default_layers(cfg.n_auto_layers)
    if max(layers) > bb.n_blocks or min(layers) < 1:
        raise ValueError(f"{model_name}: layers {layers} outside 1..{bb.n_blocks}")
    print(f"[{model_name}] blocks={bb.n_blocks} registers={bb.n_reg} heads={bb.n_heads} "
          f"patch={bb.patch} layers={layers}")
    log = []
    from tqdm import tqdm
    for _, row in tqdm(frames.iterrows(), total=len(frames), desc=f"extract {model_name}"):
        d = frame_dir(cfg, model_name, row["video_key"], row["frame_id"])
        meta_p = d / "meta.json"
        if meta_p.exists() and not overwrite:
            meta = json.loads(meta_p.read_text())
            if meta["layers"] == layers and meta["resolution"] == cfg.resolution:
                log.append(meta["log"])
                continue
        rgb = read_frame_rgb(row["frame_path"])
        mask = read_mask(row["mask_path"])
        if mask.shape != rgb.shape[:2]:
            raise ValueError(f"mask {mask.shape} vs frame {rgb.shape} for {row['video_id']}/{row['frame_id']}")
        H, W = input_size(*rgb.shape[:2], cfg.resolution, bb.patch)
        gh, gw = H // bb.patch, W // bb.patch
        cov = coverage_grid(mask, (gh, gw))
        lab = patch_labels(cov, cfg.needle_cov_thresh)
        o = bb.forward(preprocess(rgb, (H, W), device), layers, cfg.amp)

        d.mkdir(parents=True, exist_ok=True)
        for l, f in o.feats.items():
            np.save(d / f"L{l:02d}.npy", F.normalize(f, dim=-1).cpu().numpy().astype(np.float16))
        np.save(d / "coverage.npy", cov.astype(np.float32))

        # last-layer attention from needle query patches (mean over the mask's patches)
        qpatch = np.flatnonzero(lab.ravel() == NEEDLE)
        if len(qpatch) == 0:
            qpatch = np.flatnonzero(cov.ravel() > 0)
        n_query = int(len(qpatch))
        if n_query:
            q = torch.as_tensor(qpatch + bb.n_prefix, device=device)
            a = bb.last_attention(o, q).mean(1)                   # (H, T)
            np.save(d / "attn_patches.npy", a[:, bb.n_prefix:].cpu().numpy().astype(np.float32))
            np.save(d / "attn_prefix.npy", a[:, :bb.n_prefix].cpu().numpy().astype(np.float32))
        entry = {"model": model_name, "video_id": row["video_id"], "video_key": row["video_key"],
                 "frame_id": str(row["frame_id"]), "grid": [gh, gw], "input_size": [H, W],
                 "n_needle": int((lab == NEEDLE).sum()), "n_ignore": int((lab == -1).sum()),
                 "n_background": int((lab == 0).sum()), "n_attn_query": n_query,
                 "flag_few_needle": bool((lab == NEEDLE).sum() < cfg.min_needle_patches)}
        meta = {**entry, "layers": layers, "resolution": cfg.resolution, "n_registers": bb.n_reg,
                "n_blocks": bb.n_blocks,
                "n_heads": bb.n_heads, "patch": bb.patch, "frame_hw": list(rgb.shape[:2]),
                "needle_cov_thresh": cfg.needle_cov_thresh, "log": entry}
        meta_p.write_text(json.dumps(meta))
        log.append(entry)
    return log
