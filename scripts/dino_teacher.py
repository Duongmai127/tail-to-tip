"""
DINOv3 foreground teacher for the needle model (see src/curved_needle_tracking/dino_teacher.py).

  bank   build the prototype bank from training videos only
  maps   write S_needle maps for every frame of one or more split JSONs (shardable across GPUs)

    CUDA_VISIBLE_DEVICES=0 python scripts/dino_teacher.py bank --teacher-dir outputs/dino_teacher_L18 \
        --bank-json splits/eligible/train.json
    CUDA_VISIBLE_DEVICES=0 python scripts/dino_teacher.py maps --teacher-dir outputs/dino_teacher_L18 \
        --json splits/final/val.json --shard 0 2 &
    CUDA_VISIBLE_DEVICES=1 python scripts/dino_teacher.py maps --teacher-dir outputs/dino_teacher_L18 \
        --json splits/final/val.json --shard 1 2

`maps` also logs, per frame, the patch-level AUROC / AP of S (needle = coverage >= 0.3 vs
background = coverage 0) to <teacher_dir>/teacher_quality_<json stem>_<shard>.csv.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from curved_needle_tracking.config import seed_everything
from curved_needle_tracking.dataset import load_annotations, subsample_frames
from curved_needle_tracking.dino_teacher import (Teacher, build_bank, load_bank, map_path, needle_map, patch_stats,
                                                 prefetch, save_bank)


def even(items, k):
    if k <= 0 or not items:
        return []
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, min(k, len(items)))).astype(int))
    return [items[i] for i in idx]


def cmd_bank(a):
    anns = []
    for j in a.bank_json:
        anns += load_annotations(j, json.loads(a.path_remap))
    by = defaultdict(list)
    for x in anns:
        by[x["video_name"]].append(x)
    pick = []
    for v in sorted(by):
        pick += even(sorted(by[v], key=lambda x: x["frame_id"]), a.frames_per_video)
    print(f"bank: {len(pick)} frames from {len(by)} videos ({a.bank_json})")
    device = torch.device("cuda")
    t = Teacher(a.layers, a.resolution, device)
    bank = build_bank(t, pick, bank_min_cov=a.bank_min_cov, require_skeleton=not a.no_skeleton,
                      k_needle=a.k_needle, k_bg=a.k_bg, bg_per_frame=a.bg_per_frame, seed=a.seed, k_hard=a.k_hard)
    meta = {"layers": a.layers, "resolution": a.resolution, "tau": a.tau, "bank_json": a.bank_json,
            "bank_min_cov": a.bank_min_cov, "require_skeleton": not a.no_skeleton, "k_needle": a.k_needle,
            "k_bg": a.k_bg, "k_hard": a.k_hard, "frames_per_video": a.frames_per_video, "model": "dinov3_vitl16"}
    save_bank(Path(a.teacher_dir) / "bank.npz", bank, meta)
    print(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in bank.items()
                      if k not in ("needle", "bg")}, indent=1))


def cmd_maps(a):
    device = torch.device("cuda")
    needle, bg, meta = load_bank(a.teacher_dir, device)
    t = Teacher(meta["layers"], meta["resolution"], device)
    tau = meta["tau"]
    for j in a.json:
        anns = subsample_frames(load_annotations(j, json.loads(a.path_remap)), a.frame_stride)
        anns = anns[a.shard[0]::a.shard[1]]
        todo = [x for x in anns if a.overwrite or not map_path(a.teacher_dir, x["video_name"], x["frame_id"]).exists()]
        print(f"{j}: shard {a.shard[0]}/{a.shard[1]} {len(anns)} frames, {len(todo)} to compute")
        rows = []
        for ann, rgb, mask in tqdm(prefetch(todo), total=len(todo), desc=f"maps {Path(j).stem}"):
            f, grid = t.features(rgb)
            S, margin = needle_map(f, needle, bg, tau)
            S = S.view(grid).cpu().numpy()
            p = map_path(a.teacher_dir, ann["video_name"], ann["frame_id"])
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, S.astype(np.float16))
            cov, _ = patch_stats(mask, grid)
            pos, neg = cov >= 0.3, cov == 0
            y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
            s = np.r_[S[pos], S[neg]]
            ok = 0 < y.sum() < len(y)
            rows.append({"video_name": ann["video_name"], "frame_id": ann["frame_id"], "n_needle": int(pos.sum()),
                         "auroc": roc_auc_score(y, s) if ok else np.nan,
                         "ap": average_precision_score(y, s) if ok else np.nan,
                         "bg_frac_S_gt_0.5": float((S[neg] > 0.5).mean()),
                         "needle_frac_S_gt_0.5": float((S[pos] > 0.5).mean()) if pos.any() else np.nan})
        if rows:
            df = pd.DataFrame(rows)
            out = Path(a.teacher_dir) / f"teacher_quality_{Path(j).stem}_{a.shard[0]}of{a.shard[1]}.csv"
            df.to_csv(out, index=False)
            print(f"teacher quality on {len(df)} frames: AUROC {df['auroc'].mean():.4f}  AP {df['ap'].mean():.4f}  "
                  f"bg patches with S>0.5 {100 * df['bg_frac_S_gt_0.5'].mean():.2f}%  "
                  f"needle patches with S>0.5 {100 * df['needle_frac_S_gt_0.5'].mean():.1f}%  -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bank")
    b.add_argument("--bank-json", nargs="+", default=["splits/eligible/train.json"])
    b.add_argument("--layers", nargs="+", type=int, default=[18])
    b.add_argument("--resolution", type=int, default=896)
    b.add_argument("--tau", type=float, default=0.05)
    b.add_argument("--bank-min-cov", type=float, default=0.25)
    b.add_argument("--no-skeleton", action="store_true", help="do not require the skeleton to cross the patch")
    b.add_argument("--k-needle", type=int, default=8)
    b.add_argument("--k-bg", type=int, default=16)
    b.add_argument("--bg-per-frame", type=int, default=256)
    b.add_argument("--k-hard", type=int, default=0,
                   help="hard-negative clusters mined from background the first bank calls needle (0 = off)")
    b.add_argument("--frames-per-video", type=int, default=10)
    m = sub.add_parser("maps")
    m.add_argument("--json", nargs="+", required=True)
    m.add_argument("--shard", nargs=2, type=int, default=[0, 1], metavar=("I", "N"))
    m.add_argument("--overwrite", action="store_true")
    m.add_argument("--frame-stride", type=int, default=1,
                   help="only every n-th frame of each video (match the training config's frame_stride)")
    for p in (b, m):
        p.add_argument("--teacher-dir", required=True)
        p.add_argument("--path-remap", default="{}", help='JSON, e.g. {"/old": "/new"}')
        p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_everything(a.seed)
    {"bank": cmd_bank, "maps": cmd_maps}[a.cmd](a)


if __name__ == "__main__":
    main()
