"""
Review the ordered-shaft targets of NeedleDataset (polyline_points > 0) before training.

    uv run python scripts/check_polyline_targets.py --config configs/local/polyline768.yaml --split train \
        --n 24 --augment --out outputs/polyline/target_check

Writes <out>/<split>_<i>.jpg: the (augmented) image with the GT mask outline (green), the dense GT
pieces (white), the K ordered points (red = first / tail side -> blue = last / tip side), breaks
as yellow crosses at the gap midpoints, the end types as text, and the centerline heat in the
lower-left inset. Also prints target statistics over --stats frames (pieces, end types, unoriented
frames, frames with nothing visible).
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from curved_needle_tracking.config import Config, config_parser
from curved_needle_tracking.dataset import END_NAMES, IMAGENET_MEAN, IMAGENET_STD, NeedleDataset, build_transform


def main():
    p = config_parser(__doc__)
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--stats", type=int, default=500, help="frames for the statistics (0 = all)")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--out", default="outputs/polyline/target_check")
    a = p.parse_args()
    cfg = Config.load(a.config, a.overrides)
    path = {"train": cfg.train_json, "val": cfg.val_json, "test": cfg.test_json}[a.split]
    ds = NeedleDataset(path, transform=build_transform(cfg, train=a.augment), img_size=cfg.img_size,
                       tail_sigma=cfg.tail_sigma, tip_sigma=cfg.tip_sigma, path_remap=cfg.path_remap,
                       cl_sigma=cfg.cl_sigma, dir_band_px=cfg.dir_band_px, polyline_points=cfg.poly_points,
                       poly_dense_points=cfg.poly_dense_points, poly_min_piece_px=cfg.poly_min_piece_px)
    has_pieces = sum(bool(r.get("centerline_pieces")) for r in ds.data)
    print(f"{path}: {len(ds)} frames, {has_pieces} with dense centerline_pieces "
          f"(others fall back to the sparse centerline_points)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    mean, std = np.array(IMAGENET_MEAN), np.array(IMAGENET_STD)
    for i, idx in enumerate(rng.sample(range(len(ds)), min(a.n, len(ds)))):
        s = ds[idx]
        img = ((s["image"].permute(1, 2, 0).numpy() * std + mean).clip(0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
        cnts, _ = cv2.findContours(s["mask"][0].numpy().astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, (0, 200, 0), 1)
        D, Dp = s["poly_dense"].numpy(), s["poly_dense_piece"].numpy()
        for k in range(len(D) - 1):
            if Dp[k] >= 0 and Dp[k] == Dp[k + 1]:
                cv2.line(img, tuple(np.round(D[k]).astype(int)), tuple(np.round(D[k + 1]).astype(int)), (255, 255, 255), 1)
        P, brk = s["poly_points"].numpy(), s["poly_breaks"].numpy()
        for k, q in enumerate(P):
            t = k / (len(P) - 1)
            cv2.circle(img, tuple(np.round(q).astype(int)), 3, (int(255 * t), 0, int(255 * (1 - t))), -1)
        for k in np.nonzero(brk > 0.5)[0]:
            m = np.round(0.5 * (P[k] + P[k + 1])).astype(int)
            cv2.drawMarker(img, tuple(m), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
        heat = (s["centerline_heatmap"][0].numpy() * 255).astype(np.uint8)
        inset = cv2.resize(cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO), (img.shape[1] // 4, img.shape[0] // 4))
        img[-inset.shape[0]:, :inset.shape[1]] = inset
        e = s["poly_ends"].numpy()
        txt = (f"{ds.data[idx]['video_name'].split('/')[-1]} {ds.data[idx]['frame_id']} valid={int(s['poly_valid'])} "
               f"oriented={int(s['poly_oriented'])} first={END_NAMES[e[0]]} last={END_NAMES[e[1]]} "
               f"kp_valid={s['kp_valid'].numpy().astype(int).tolist()}")
        cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{a.split}_{i:03d}.jpg"), img)

    n = len(ds) if a.stats <= 0 else min(a.stats, len(ds))
    c = Counter()
    for idx in rng.sample(range(len(ds)), n):
        s = ds[idx]
        c["frames"] += 1
        c["invalid"] += int(s["poly_valid"] < 0.5)
        c["unoriented"] += int(s["poly_oriented"] < 0.5)
        c[f"pieces_{int(s['poly_breaks'].sum()) + 1}"] += int(s["poly_valid"] > 0.5)
        for k, name in enumerate(("first", "last")):
            c[f"{name}_{END_NAMES[int(s['poly_ends'][k])]}"] += int(s["poly_valid"] > 0.5)
        # a labelled-visible tail / tip that is not typed "endpoint" (should be ~0 without augmentation)
        for k, name in enumerate(("tail", "tip")):
            c[f"{name}_visible_not_endpoint"] += int(s["kp_valid"][k] > 0 and s["poly_ends"][k] != 0
                                                     and s["poly_valid"] > 0.5)
    print(dict(sorted(c.items())))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
