"""
Inference latency of the baseline and the ordered-shaft arms (random weights; batch 1, fp16, channels_last).

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/bench_latency.py --config configs/local/polyline768.yaml

Prints the mean forward time over --iters runs after --warmup runs for: baseline (no shaft heads),
E1 (fields), E4 (polyline head), E2 (both). Also the parameter count of each.
"""

from __future__ import annotations

import time

import torch

from curved_needle_tracking.config import Config, config_parser
from curved_needle_tracking.model import build_model

ARMS = {"baseline": ["shaft_fields=false", "polyline_head=false"], "E1": ["polyline_head=false"],
        "E4": ["shaft_fields=false"], "E2": []}


def main():
    p = config_parser(__doc__)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    a = p.parse_args()
    for name, over in ARMS.items():
        cfg = Config.load(a.config, a.overrides + over)
        m = build_model(cfg, pretrained=False).cuda().eval().to(memory_format=torch.channels_last)
        x = torch.randn(1, 3, cfg.img_size, cfg.img_size, device="cuda").contiguous(memory_format=torch.channels_last)
        aux = cfg.shaft_fields or cfg.polyline_head
        with torch.no_grad(), torch.autocast("cuda"):
            for _ in range(a.warmup):
                m(x, return_aux=aux)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(a.iters):
                m(x, return_aux=aux)
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t) / a.iters * 1000
        n = sum(q.numel() for q in m.parameters()) / 1e6
        print(f"{name:9s} {ms:6.1f} ms   {n:6.2f} M params")


if __name__ == "__main__":
    main()
