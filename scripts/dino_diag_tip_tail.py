"""
Diagnostic: does a DINO needle prototype transfer to an unseen setup, and can it tell tip, tail
and shaft apart?  Compares input resolutions x blocks on frames of a held-out video.

Prototypes (per resolution x block) are built from training videos only, excluding every video in
--exclude-groups (so the held-out video's background / lighting is unseen):
  tip / tail / shaft   coverage-weighted trimmed mean of needle patches in that arc-length region
                       (tail = first --frac of the centerline, tip = last --frac, shaft = between;
                       tip / tail regions only from frames where that keypoint is visible)
  background           spherical k-means (k=8) on sampled background patches
Margin map for part P:  cos(f, proto_P) - max_k cos(f, bg_k).

Outputs (<out>/):
  heatmaps/<frame>_zoom.png, _full.png   rows = resolution x block, cols = GT regions, tip, tail, shaft margin
  metrics.csv                            per config x part, on all frames of the held-out video:
      auroc_vs_bg      part patches vs background patches (score = part margin)
      auroc_vs_needle  part patches vs the other two parts' patches (identity, score = part margin)
      mean_margin_*    mean part margin on tip / tail / shaft / background patches
  confusion.csv                          argmax over the three part cosines, needle patches only

    CUDA_VISIBLE_DEVICES=0 python scripts/dino_diag_tip_tail.py --out outputs/dino_diag_tip_tail
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from curved_needle_tracking.config import seed_everything
from curved_needle_tracking.dino_viz.backbones import Backbone, preprocess
from curved_needle_tracking.dino_viz.data import (BACKGROUND, NEEDLE, coverage_grid, input_size, patch_labels,
                                                  read_frame_rgb, read_mask)
from curved_needle_tracking.dino_viz.plotting import (DIV, SERIES, TEXT2, colorbar, img_ax, overlay, plt, save,
                                                      set_zoom, upsample, zoom_box)
from curved_needle_tracking.dino_viz.prototypes import robust_mean, spherical_kmeans

PARTS = ("tip", "tail", "shaft")
PART_ID = {"tail": 0, "shaft": 1, "tip": 2}
PART_COLOR = {"tip": SERIES[0], "shaft": SERIES[1], "tail": SERIES[2]}


def load_entries(splits):
    out = []
    for p in splits:
        for e in json.load(open(p)):
            e["split"] = Path(p).stem
            out.append(e)
    return out


def even(items, k):
    if not items or k <= 0:
        return []
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, min(k, len(items)))).astype(int))
    return [items[i] for i in idx]


def region_labels(e, cov, lab, frame_hw, frac, max_dist_patches=1.5) -> np.ndarray:
    """Per patch: 0 tail, 1 shaft, 2 tip, -1 not a (region-assignable) needle patch."""
    gh, gw = cov.shape
    reg = np.full(cov.shape, -1, np.int8)
    cl = e.get("centerline_points")
    if not cl or len(cl) < 2 or not e.get("oriented", False):
        return reg
    pts = np.asarray(cl, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    dense_s = np.linspace(0, s[-1], max(int(s[-1] / 2), 2))
    dense = np.stack([np.interp(dense_s, s, pts[:, 0]), np.interp(dense_s, s, pts[:, 1])], 1)
    h, w = frame_hw
    rr, cc = np.nonzero(lab == NEEDLE)
    centers = np.stack([(cc + 0.5) * w / gw, (rr + 0.5) * h / gh], 1)
    d = np.linalg.norm(centers[:, None] - dense[None], axis=2)
    j = d.argmin(1)
    frac_s = dense_s[j] / max(s[-1], 1e-9)
    ok = d[np.arange(len(j)), j] <= max_dist_patches * h / gh
    tip_vis, tail_vis = not e.get("tip_occluded", True), not e.get("tail_occluded", True)
    for r, c, fs, k in zip(rr, cc, frac_s, ok):
        if not k:
            continue
        if fs >= 1 - frac:
            reg[r, c] = PART_ID["tip"] if tip_vis else -1
        elif fs <= frac:
            reg[r, c] = PART_ID["tail"] if tail_vis else -1
        else:
            reg[r, c] = PART_ID["shaft"]
    return reg


def run_frame(bb, e, res, layers, args, device):
    rgb = read_frame_rgb(e["frame_path"])
    mask = read_mask(e["mask_path"])
    H, W = input_size(*rgb.shape[:2], res, bb.patch)
    grid = (H // bb.patch, W // bb.patch)
    cov = coverage_grid(mask, grid)
    lab = patch_labels(cov, args.cov_thresh)
    reg = region_labels(e, cov, lab, rgb.shape[:2], args.frac)
    o = bb.forward(preprocess(rgb, (H, W), device), layers)
    feats = {l: F.normalize(f, dim=-1) for l, f in o.feats.items()}
    return rgb, mask, grid, cov, lab, reg, feats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=[f"splits/eligible/{s}.json" for s in ("train", "val", "test")])
    ap.add_argument("--heldout", default="2-24 stent with arms/2026-03-09_cadaver1")
    ap.add_argument("--exclude-groups", nargs="+", default=["2-24 stent with arms"],
                    help="video_name prefixes left out of the prototypes (unseen setups)")
    ap.add_argument("--model", default="dinov3_vitl16")
    ap.add_argument("--res", nargs="+", type=int, default=[896, 1072])
    ap.add_argument("--layers", nargs="+", type=int, default=[20, 24])
    ap.add_argument("--proto-frames-per-video", type=int, default=2)
    ap.add_argument("--show", type=int, default=3, help="held-out frames to draw")
    ap.add_argument("--frac", type=float, default=0.2, help="tip / tail = last / first fraction of arc length")
    ap.add_argument("--cov-thresh", type=float, default=0.3)
    ap.add_argument("--k-bg", type=int, default=8)
    ap.add_argument("--bg-per-frame", type=int, default=256)
    ap.add_argument("--out", default="outputs/dino_diag_tip_tail")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=110)
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)

    entries = load_entries(args.splits)
    by_vid = {}
    for e in entries:
        by_vid.setdefault(e["video_name"], []).append(e)
    held = sorted(by_vid[args.heldout], key=lambda e: e["frame_id"])
    proto_frames = []
    for v, es in sorted(by_vid.items()):
        if v == args.heldout or any(v.startswith(g) for g in args.exclude_groups):
            continue
        es = sorted(es, key=lambda e: e["frame_id"])
        both = [e for e in es if e.get("oriented") and not e["tip_occluded"] and not e["tail_occluded"]]
        proto_frames += even(both or es, args.proto_frames_per_video)
    both_held = [e for e in held if not e["tip_occluded"] and not e["tail_occluded"]]
    show = even(both_held or held, args.show)
    print(f"prototypes from {len(proto_frames)} frames of {len({e['video_name'] for e in proto_frames})} videos "
          f"(excluding {args.exclude_groups}); held-out {args.heldout}: {len(held)} frames, drawing "
          f"{[e['frame_id'] for e in show]}")

    bb = Backbone(args.model, device)
    print(f"{args.model}: blocks={bb.n_blocks} registers={bb.n_reg} patch={bb.patch}")
    configs = [(r, l) for r in args.res for l in args.layers]

    # ---- prototypes per (res, layer) ---------------------------------------------------------
    protos = {}
    for res in args.res:
        pools = {l: {"x": [], "w": [], "reg": [], "bg": []} for l in args.layers}
        for e in proto_frames:
            _, _, _, cov, lab, reg, feats = run_frame(bb, e, res, args.layers, args, device)
            ni = np.flatnonzero(reg.ravel() >= 0)
            bi = np.flatnonzero(lab.ravel() == BACKGROUND)
            bi = rng.choice(bi, min(args.bg_per_frame, len(bi)), replace=False)
            for l in args.layers:
                f = feats[l]
                pools[l]["x"].append(f[ni])
                pools[l]["w"].append(torch.from_numpy(cov.ravel()[ni]).to(device))
                pools[l]["reg"].append(reg.ravel()[ni])
                pools[l]["bg"].append(f[bi])
        for l in args.layers:
            p = pools[l]
            x, w, reg = torch.cat(p["x"]), torch.cat(p["w"]), np.concatenate(p["reg"])
            P = {}
            for part in PARTS:
                m = torch.from_numpy(reg == PART_ID[part]).to(device)
                P[part] = robust_mean(x[m], w[m], 0.1, 2)
            xb = torch.cat(p["bg"])
            P["bg"], _ = spherical_kmeans(xb, torch.ones(len(xb), device=device), args.k_bg, 50, 3, args.seed)
            P["n"] = {part: int((reg == PART_ID[part]).sum()) for part in PARTS}
            cos_parts = {a: {b: float(P[a] @ P[b]) for b in PARTS} for a in PARTS}
            protos[(res, l)] = P
            print(f"  res {res} L{l}: prototype patches {P['n']}; cos tip-tail {cos_parts['tip']['tail']:.3f} "
                  f"tip-shaft {cos_parts['tip']['shaft']:.3f} tail-shaft {cos_parts['tail']['shaft']:.3f}")

    # ---- held-out frames: margins, metrics, figures ---------------------------------------------
    rows, conf_rows = [], []
    per_cfg = {c: {"m": {p: [] for p in PARTS}, "c": {p: [] for p in PARTS}, "reg": [], "lab": []} for c in configs}
    drawn = {}
    show_ids = {e["frame_id"] for e in show}
    for e in held:
        for res in args.res:
            rgb, mask, grid, cov, lab, reg, feats = run_frame(bb, e, res, args.layers, args, device)
            for l in args.layers:
                P = protos[(res, l)]
                f = feats[l]
                bgmax = (f @ P["bg"].T).max(1).values
                acc = per_cfg[(res, l)]
                maps = {}
                for part in PARTS:
                    c = f @ P[part]
                    m = (c - bgmax).cpu().numpy()
                    acc["m"][part].append(m)
                    acc["c"][part].append(c.cpu().numpy())
                    maps[part] = m.reshape(grid)
                acc["reg"].append(reg.ravel())
                acc["lab"].append(lab.ravel())
                if e["frame_id"] in show_ids:
                    drawn.setdefault(e["frame_id"], {"rgb": rgb, "mask": mask, "e": e})[(res, l)] = (maps, reg, grid)

    for (res, l), acc in per_cfg.items():
        reg = np.concatenate(acc["reg"])
        lab = np.concatenate(acc["lab"])
        is_bg = lab == BACKGROUND
        for part in PARTS:
            m = np.concatenate(acc["m"][part])
            is_p = reg == PART_ID[part]
            other = (reg >= 0) & ~is_p
            row = {"res": res, "layer": l, "part": part, "n_part": int(is_p.sum()), "n_other_needle": int(other.sum()),
                   "n_bg": int(is_bg.sum()), "n_proto_patches": protos[(res, l)]["n"][part]}
            yb = np.r_[np.ones(is_p.sum()), np.zeros(is_bg.sum())]
            row["auroc_vs_bg"] = roc_auc_score(yb, np.r_[m[is_p], m[is_bg]]) if is_p.any() else np.nan
            yo = np.r_[np.ones(is_p.sum()), np.zeros(other.sum())]
            row["auroc_vs_needle"] = roc_auc_score(yo, np.r_[m[is_p], m[other]]) if is_p.any() and other.any() else np.nan
            for q in PARTS:
                sel = reg == PART_ID[q]
                row[f"mean_margin_on_{q}"] = float(m[sel].mean()) if sel.any() else np.nan
            row["mean_margin_on_bg"] = float(m[is_bg].mean())
            row["frac_bg_margin_pos"] = float((m[is_bg] > 0).mean())
            rows.append(row)
        # which part prototype wins on each region-labelled needle patch
        C = np.stack([np.concatenate(acc["c"][p]) for p in PARTS], 1)
        pred = np.array(PARTS)[C.argmax(1)]
        for q in PARTS:
            sel = reg == PART_ID[q]
            r = {"res": res, "layer": l, "true": q, "n": int(sel.sum())}
            for p in PARTS:
                r[f"pred_{p}"] = float((pred[sel] == p).mean()) if sel.any() else np.nan
            conf_rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(out / "confusion.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nheld-out metrics (all frames of the held-out video):")
    print(df[["res", "layer", "part", "n_part", "auroc_vs_bg", "auroc_vs_needle", "mean_margin_on_tip",
              "mean_margin_on_tail", "mean_margin_on_shaft", "mean_margin_on_bg", "frac_bg_margin_pos"]]
          .round(3).to_string(index=False))
    conf["balanced_acc_term"] = [r[f"pred_{r['true']}"] for _, r in conf.iterrows()]
    print("\nargmax part (rows = true region):")
    print(conf.drop(columns="balanced_acc_term").round(3).to_string(index=False))
    print("\nbalanced accuracy of argmax part:")
    print(conf.groupby(["res", "layer"])["balanced_acc_term"].mean().round(3).to_string())

    # ---- figures -----------------------------------------------------------------------------
    for fid, d in drawn.items():
        rgb, mask, e = d["rgb"], d["mask"], d["e"]
        box = zoom_box(mask, pad=0.5, min_side=240)
        allm = np.concatenate([d[c][0][p].ravel() for c in configs for p in PARTS])
        lim = float(np.quantile(np.abs(allm), 0.995))
        for zoom in (True, False):
            fig, ax = plt.subplots(len(configs), 4, figsize=(14.5, 3.5 * len(configs)), layout="constrained",
                                   squeeze=False)
            for i, c in enumerate(configs):
                maps, reg, grid = d[c]
                res, l = c
                gh, gw = grid
                img_ax(ax[i, 0], rgb, f"{res}px  L{l}: GT regions ({gh}x{gw} patches)", mask)
                sy, sx = rgb.shape[0] / gh, rgb.shape[1] / gw
                for part in PARTS:
                    for r, cc in zip(*np.nonzero(reg == PART_ID[part])):
                        ax[i, 0].add_patch(plt.Rectangle((cc * sx, r * sy), sx, sy, fill=False,
                                                         ec=PART_COLOR[part], lw=1.2))
                for kp, col in (("tip", PART_COLOR["tip"]), ("tail", PART_COLOR["tail"])):
                    xy = e.get(f"{kp}_coords")
                    if xy and not e.get(f"{kp}_occluded", True):
                        ax[i, 0].plot(*xy, "o", ms=7, mfc=col, mec="white", mew=1.5)
                for j, part in enumerate(PARTS, 1):
                    up = upsample(maps[part], rgb.shape[:2])
                    sel = reg == PART_ID[part]
                    mean_on = maps[part][sel].mean() if sel.any() else np.nan
                    img_ax(ax[i, j], overlay(rgb, up, DIV, -lim, lim, 0.75), None, mask)
                    ax[i, j].set_title(f"{part} margin  ({res}px L{l}); mean on GT {part} {mean_on:+.2f}",
                                       loc="left", fontsize=8.5)
                if zoom:
                    for j in range(4):
                        set_zoom(ax[i, j], box)
            colorbar(fig, ax[:, -1].tolist(), DIV, -lim, lim,
                     "cos(part proto) - max cos(bg clusters); red = closer to the part")
            fig.suptitle(f"{args.model}  held-out {e['video_name']} frame {fid}; squares: GT tip (blue), shaft "
                         f"(orange), tail (aqua) patches; dots: GT keypoints", x=0.01, ha="left", color=TEXT2)
            save(fig, out / "heatmaps" / f"{fid}_{'zoom' if zoom else 'full'}.png", args.dpi)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
