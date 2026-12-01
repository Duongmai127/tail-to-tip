"""
Shared evaluation used by scripts/evaluate.py and scripts/eval_sequences.py.

One model pass over a split gives a per-frame table (predict_frames); the visibility
decision, including temporal smoothing along each sequence, is made on that table
(decide_visibility), and every metric is computed from it. Both scripts therefore report
the same numbers.

Coordinates and pixel errors in the table are in reference pixels (cfg.metric_ref_size,
512 by default), whatever img_size the model runs at.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .dataset import build_dataset, build_loader
from .metrics import GT_VIS_CODES, KP_NAMES, EndpointStats, endpoint_errors, mask_metrics
from .model import build_model, load_checkpoint
from .skeleton import skeletonize

MASK_KEYS = ("dice", "precision", "recall", "dice_tol", "cl_recall", "cl_precision", "cl_dice")


# ---- DINO-prior gating and endpoint geometry --------------------------------------------------
def gate_mask(mask_logits: torch.Tensor, gate: torch.Tensor, thresh: float) -> tuple[torch.Tensor, np.ndarray]:
    """
    Remove predicted mask components (prob > 0.5, 8-connected) whose mean gate value is below
    thresh. mask_logits [B,1,H,W], gate [B,1,H,W] in [0,1]. Returns (gated logits, removed pixels per frame).
    """
    out = mask_logits.clone()
    pred = (torch.sigmoid(mask_logits.float()) > 0.5)[:, 0].cpu().numpy().astype(np.uint8)
    g = gate[:, 0].float().cpu().numpy()
    removed = np.zeros(len(pred), np.int64)
    for b in range(len(pred)):
        n, lab = cv2.connectedComponents(pred[b], connectivity=8)
        if n <= 1:
            continue
        means = np.bincount(lab.ravel(), weights=g[b].ravel(), minlength=n) / np.maximum(
            np.bincount(lab.ravel(), minlength=n), 1)
        drop = np.flatnonzero(means < thresh)
        drop = drop[drop > 0]
        if len(drop):
            kill = np.isin(lab, drop)
            removed[b] = int(kill.sum())
            out[b, 0][torch.from_numpy(kill).to(out.device)] = -20.0
    return out, removed


def skeleton_endpoints(mask: np.ndarray, min_area: float) -> np.ndarray:
    """(K, 2) x/y skeleton endpoints (pixels with at most one 8-neighbour on the skeleton) of the mask
    components >= min_area pixels. A closed loop has no endpoints."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area])
    if not keep.any():
        return np.zeros((0, 2))
    sk = skeletonize(keep).astype(np.uint8)
    nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - sk
    ys, xs = np.nonzero(sk & (nb <= 1))
    return np.stack([xs, ys], 1).astype(np.float64)


# ---- model + one pass ------------------------------------------------------------------
def load_model(cfg, checkpoint, device):
    torch.backends.cudnn.benchmark = getattr(cfg, "cudnn_benchmark", False)
    model = build_model(cfg, pretrained=False)
    info = load_checkpoint(checkpoint, model, map_location=device)
    model = model.to(device).eval()
    if getattr(cfg, "channels_last", False):
        model = model.to(memory_format=torch.channels_last)
    return model, info


@torch.no_grad()
def predict_frames(model, cfg, split: str, device) -> tuple[pd.DataFrame, object]:
    """
    -> (table with one row per frame in split order, dataset). Columns:
        idx, seq, frame, frame_path
        <kp>_pred_x/_pred_y   heatmap argmax (ref px)      <kp>_peak   heatmap peak (sigmoid)
        <kp>_presence_prob    visibility head probability (nan without a head)
        <kp>_gt_x/_gt_y       GT (ref px, nan if hidden)   <kp>_visible  GT visibility (0/1)
        <kp>_end_dist         distance (ref px) from the heatmap argmax to the nearest skeleton endpoint
                              of the (gated) predicted mask (inf if the mask has none)
        mask_<metric>         per-frame mask metrics (see metrics.mask_metrics), after cfg.mask_gate
        mask_gate_removed_px  predicted mask pixels removed by the gate (ref px^2)
    """
    gate_mode = getattr(cfg, "mask_gate", "none")
    if gate_mode not in ("none", "student", "teacher"):
        raise ValueError(f"mask_gate must be none / student / teacher, got {gate_mode!r}")
    ds = build_dataset(cfg, split, augment=False)
    loader = build_loader(cfg, ds, shuffle=False, pin_memory=device.type == "cuda")
    s = cfg.metric_ref_size / cfg.img_size
    r = cfg.img_size / cfg.metric_ref_size
    tol, iters = max(1, round(r)), max(10, round(10 * r))
    rows, i0 = [], 0
    for batch in tqdm(loader, desc=f"{split} frames"):
        image = batch["image"].to(device)
        if getattr(cfg, "channels_last", False):
            image = image.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", enabled=cfg.amp and device.type == "cuda"):
            mask_l, heat_l, pres_l, prior_l = model(image, return_prior=True)
        removed = np.zeros(len(image), np.int64)
        if gate_mode == "student":
            if prior_l is None:
                raise ValueError("mask_gate=student needs a model trained with dino_prior_head")
            mask_l, removed = gate_mask(mask_l, torch.sigmoid(prior_l.float()), cfg.mask_gate_thresh)
        elif gate_mode == "teacher":
            if "dino_prior" not in batch:
                raise ValueError("mask_gate=teacher needs dino_teacher_dir")
            mask_l, removed = gate_mask(mask_l, batch["dino_prior"].to(device), cfg.mask_gate_thresh)
        pred_bin = (torch.sigmoid(mask_l.float()) > 0.5)[:, 0].cpu().numpy()
        p = torch.sigmoid(heat_l.float())
        B, K, H, W = p.shape
        peak, arg = p.view(B, K, -1).max(dim=2)
        xy = torch.stack([(arg % W).float(), (arg // W).float()], dim=2).cpu().numpy() * s
        peak = peak.cpu().numpy()
        prob = torch.sigmoid(pres_l.float()).cpu().numpy() if pres_l is not None else None
        g = batch["keypoints"].view(-1, 2, 2).numpy() * cfg.img_size * s
        v = batch["kp_valid"].numpy()
        mm = mask_metrics(mask_l, batch["mask"].to(device), tol, iters)
        min_area = getattr(cfg, "endpoint_min_area_px", 20.0) / s ** 2
        for b in range(B):
            ends = skeleton_endpoints(pred_bin[b], min_area) * s
            ann = ds.data[i0 + b]
            row = {"idx": i0 + b, "seq": ann["video_name"], "frame": int(ann["frame_id"]),
                   "frame_path": ann["frame_path"]}
            for k, name in enumerate(KP_NAMES):
                row.update({f"{name}_pred_x": xy[b, k, 0], f"{name}_pred_y": xy[b, k, 1],
                            f"{name}_peak": peak[b, k],
                            f"{name}_presence_prob": prob[b, k] if prob is not None else np.nan,
                            f"{name}_gt_x": g[b, k, 0] if v[b, k] else np.nan,
                            f"{name}_gt_y": g[b, k, 1] if v[b, k] else np.nan,
                            f"{name}_visible": int(v[b, k]),
                            f"{name}_end_dist": float(np.min(np.linalg.norm(ends - xy[b, k], axis=1)))
                            if len(ends) else np.inf})
            row.update({f"mask_{m}": mm[m][b] for m in MASK_KEYS})
            row["mask_gate_removed_px"] = float(removed[b] * s ** 2)
            rows.append(row)
        i0 += B
    return pd.DataFrame(rows), ds


# ---- visibility decision --------------------------------------------------------------------
def stretches(df: pd.DataFrame) -> np.ndarray:
    """Stretch id per row (df sorted by seq, frame): a new stretch at a new sequence or a frame gap."""
    new = (df["seq"] != df["seq"].shift()) | (df["frame"] != df["frame"].shift() + 1)
    return new.cumsum().to_numpy()


def _hysteresis(score: np.ndarray, on: float, off: float, start: float) -> np.ndarray:
    out, state = np.zeros(len(score), bool), None
    for i, x in enumerate(score):
        state = (x > start) if state is None else (x >= off if state else x > on)
        out[i] = state
    return out


def _majority(b: np.ndarray, window: int) -> np.ndarray:
    h = window // 2
    c = np.concatenate([[0], np.cumsum(b.astype(int))])
    lo, hi = np.maximum(np.arange(len(b)) - h, 0), np.minimum(np.arange(len(b)) + h + 1, len(b))
    return (c[hi] - c[lo]) / (hi - lo) > 0.5


def decide_visibility(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """
    Adds <kp>_present (0/1) from cfg.presence_source and cfg.visibility_smoothing.
    Returns the table sorted by (seq, frame).
    """
    df = df.sort_values(["seq", "frame"]).reset_index(drop=True)
    has_head = df["tip_presence_prob"].notna().any()
    src = cfg.presence_source if has_head else "heatmap"
    mode = cfg.visibility_smoothing
    if mode not in ("none", "majority", "hysteresis"):
        raise ValueError(f"visibility_smoothing must be none / majority / hysteresis, got {mode!r}")
    if mode == "hysteresis" and src == "head_and_peak":
        raise ValueError("hysteresis needs one score: use presence_source heatmap or head")
    st = stretches(df)
    for k, name in enumerate(KP_NAMES):
        peak, prob = df[f"{name}_peak"].to_numpy(), df[f"{name}_presence_prob"].to_numpy()
        score = prob if src == "head" else peak
        if src == "head_and_peak":
            raw = (prob > cfg.presence_thresh) & (peak > cfg.peak_thresh[k])
        else:
            raw = score > cfg.presence_thresh
        gate_px = getattr(cfg, "endpoint_gate_px", 0.0)
        if gate_px > 0:                                   # endpoint geometry: only at a mask-skeleton end
            near = df[f"{name}_end_dist"].to_numpy() <= gate_px
            raw = raw & near
            if mode == "hysteresis":
                score = np.where(near, score, 0.0)
        present = np.zeros(len(df), bool)
        for s in np.unique(st):
            m = st == s
            if mode == "none":
                present[m] = raw[m]
            elif mode == "majority":
                present[m] = _majority(raw[m], cfg.majority_window)
            else:
                present[m] = _hysteresis(score[m], cfg.hyst_on[k], cfg.hyst_off[k], cfg.presence_thresh)
        df[f"{name}_present"] = present.astype(int)
    return df


def rule_name(cfg, has_head: bool = True) -> str:
    src = cfg.presence_source if has_head else "heatmap"
    base = {"heatmap": f"heatmap peak > {cfg.presence_thresh}", "head": f"head > {cfg.presence_thresh}",
            "head_and_peak": f"head > {cfg.presence_thresh} and peak > {cfg.peak_thresh}"}[src]
    sm = {"none": "", "majority": f", majority over {cfg.majority_window} frames",
          "hysteresis": f", hysteresis on > {cfg.hyst_on} / off < {cfg.hyst_off}"}[cfg.visibility_smoothing]
    gate = getattr(cfg, "endpoint_gate_px", 0.0)
    eg = f", only within {gate:g} px of a mask-skeleton endpoint" if gate > 0 else ""
    mg = getattr(cfg, "mask_gate", "none")
    mgs = f"; mask gated by {mg} prior < {cfg.mask_gate_thresh}" if mg != "none" else ""
    return base + eg + sm + mgs


# ---- metrics from the table ---------------------------------------------------------------------
def add_endpoint_errors(df: pd.DataFrame, cfg) -> tuple[pd.DataFrame, dict]:
    """Adds the endpoint_errors columns (flip, *_err_px, *_false, ...) for the decided visibility."""
    ref = cfg.metric_ref_size
    t = lambda cols: torch.tensor(df[cols].to_numpy(np.float64), dtype=torch.float32)
    coords = t(["tail_pred_x", "tail_pred_y", "tip_pred_x", "tip_pred_y"]).view(-1, 2, 2)
    gt = torch.nan_to_num(t(["tail_gt_x", "tail_gt_y", "tip_gt_x", "tip_gt_y"]) / ref)
    e = endpoint_errors(coords, t(["tail_present", "tip_present"]), gt, t(["tail_visible", "tip_visible"]),
                        img_size=ref, near_px=cfg.id_near_px, scale=1.0, kp_tol=cfg.kp_tol_px)
    out = df.copy()
    for k, x in e.items():
        out[k] = x
    out["gt_visible"] = out["gt_visible"].map(lambda c: GT_VIS_CODES[int(c)])
    return out, e


def frame_summary(df: pd.DataFrame, e: dict, cfg) -> dict:
    st = EndpointStats(cfg.metric_ref_size, cfg.presence_thresh, cfg.id_near_px, kp_tol=cfg.kp_tol_px)
    st.add(e)
    hits = {n: (df[f"{n}_present"] == df[f"{n}_visible"]).to_numpy() for n in KP_NAMES}
    errs = np.concatenate([e["tail_err_px"], e["tip_err_px"]])
    out = {"dice": float(df["mask_dice"].mean()),
           "presence_acc": float(np.mean(np.concatenate(list(hits.values())))),
           "mean_px_err": float(np.nanmean(errs)) if np.isfinite(errs).any() else float("nan"),
           **{f"{n}_presence_acc": float(hits[n].mean()) for n in KP_NAMES},
           **{f"{n}_px_err": float(np.nanmean(e[f"{n}_err_px"])) if np.isfinite(e[f"{n}_err_px"]).any()
              else float("nan") for n in KP_NAMES},
           **st.compute(),
           **{f"mask_{m}": float(df[f"mask_{m}"].mean()) for m in MASK_KEYS},
           "px_unit": f"pixels of a {cfg.metric_ref_size}-px input",
           "visibility_rule": rule_name(cfg, df["tip_presence_prob"].notna().any())}
    return out


def temporal(df: pd.DataFrame) -> dict:
    """Temporal measures for one sequence (rows sorted by frame)."""
    f = df["frame"].to_numpy()
    nxt = np.diff(f) == 1
    out = {"frames": len(df), "pairs": int(nxt.sum())}
    err = np.nan_to_num(df["identity_error"].to_numpy()) > 0
    lengths, run = [], 0
    for t in range(len(df)):
        if err[t] and run and t > 0 and f[t] == f[t - 1] + 1:
            run += 1
        else:
            if run:
                lengths.append(run)
            run = 1 if err[t] else 0
    if run:
        lengths.append(run)
    out.update(identity_error_frames=int(err.sum()), identity_episodes=len(lengths),
               identity_episode_len_mean=float(np.mean(lengths)) if lengths else 0.0,
               identity_episode_len_max=int(max(lengths)) if lengths else 0)
    for name in KP_NAMES:
        P = df[[f"{name}_pred_x", f"{name}_pred_y"]].to_numpy()
        G = df[[f"{name}_gt_x", f"{name}_gt_y"]].to_numpy()
        pres, vis = df[f"{name}_present"].to_numpy() > 0, df[f"{name}_visible"].to_numpy() > 0
        ok = nxt & pres[1:] & pres[:-1] & vis[1:] & vis[:-1]
        jit = np.linalg.norm(np.diff(P, axis=0) - np.diff(G, axis=0), axis=1)[ok]
        out[f"{name}_jitter_px_mean"] = float(jit.mean()) if len(jit) else np.nan
        out[f"{name}_jitter_px_med"] = float(np.median(jit)) if len(jit) else np.nan
        out[f"{name}_jitter_pairs"] = int(len(jit))
        out[f"{name}_presence_toggles"] = int((nxt & (pres[1:] != pres[:-1])).sum())
        out[f"{name}_gt_visibility_toggles"] = int((nxt & (vis[1:] != vis[:-1])).sum())
    return out


def per_sequence(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for q, g in df.groupby("seq", sort=True):
        r = {"seq": q, **temporal(g)}
        for k in ("identity_error", "flip", "tip_false", "tail_false", "tip_miss", "tail_miss"):
            r[f"{k}_rate"] = g[k].mean()
        r["dice"] = g["mask_dice"].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def temporal_summary(per_seq: pd.DataFrame) -> dict:
    tot = per_seq.sum(numeric_only=True)
    out = {"frames": int(tot["frames"]), "pairs": int(tot["pairs"]),
           "identity_episodes_per_1000_frames": 1000 * tot["identity_episodes"] / max(tot["frames"], 1),
           "identity_episode_len_mean": tot["identity_error_frames"] / max(tot["identity_episodes"], 1),
           "identity_episode_len_max": int(per_seq["identity_episode_len_max"].max())}
    for name in KP_NAMES:
        w, m = per_seq[f"{name}_jitter_pairs"], per_seq[f"{name}_jitter_px_mean"].fillna(0)
        out[f"{name}_jitter_px_mean"] = float((w * m).sum() / max(w.sum(), 1))
        out[f"{name}_presence_toggles_per_100_pairs"] = 100 * tot[f"{name}_presence_toggles"] / max(tot["pairs"], 1)
        out[f"{name}_gt_visibility_toggles_per_100_pairs"] = (
            100 * tot[f"{name}_gt_visibility_toggles"] / max(tot["pairs"], 1))
    return out


def threshold_sweep(df: pd.DataFrame, head_thresh=(0.5,), peak_thresh=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5)) -> pd.DataFrame:
    """False / missed rates per keypoint for single-frame rules (no smoothing), from the table."""
    rows = []
    for kp in KP_NAMES:
        hid, vis = df[df[f"{kp}_visible"] == 0], df[df[f"{kp}_visible"] == 1]
        has_head = df[f"{kp}_presence_prob"].notna().any()
        for t in peak_thresh:
            rules = [("heatmap", None)] + ([("head_and_peak", h) for h in head_thresh] if has_head else [])
            for name, h in rules:
                ok = lambda d: (d[f"{kp}_peak"] > t) & ((d[f"{kp}_presence_prob"] > h) if h is not None else True)
                rows.append({"keypoint": kp, "rule": name, "head_thresh": h, "peak_thresh": t,
                             "false_rate": ok(hid).mean() if len(hid) else np.nan, "n_hidden": len(hid),
                             "miss_rate": (~ok(vis)).mean() if len(vis) else np.nan, "n_visible": len(vis)})
    return pd.DataFrame(rows)


def smoothing_sweep(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Visibility outcomes for smoothing variants of the configured single-frame rule."""
    rows = []
    variants = [("none", {})] + [("majority", {"majority_window": w}) for w in (3, 5, 7, 9)]
    if (cfg.presence_source != "head_and_peak") or not df["tip_presence_prob"].notna().any():
        variants += [("hysteresis", {"hyst_on": [on, on], "hyst_off": [off, off]})
                     for on, off in ((0.35, 0.25), (0.4, 0.2), (0.5, 0.2))]
    for mode, extra in variants:
        c = type("C", (), {**{k: getattr(cfg, k) for k in ("presence_source", "presence_thresh", "peak_thresh",
                                                           "majority_window", "hyst_on", "hyst_off",
                                                           "endpoint_gate_px")},
                           "visibility_smoothing": mode, **extra})()
        d = decide_visibility(df, c)
        st, r = stretches(d), {"smoothing": mode, **{k: str(v) for k, v in extra.items()}}
        nxt = st[1:] == st[:-1]
        for kp in KP_NAMES:
            pres, vis = d[f"{kp}_present"].to_numpy() > 0, d[f"{kp}_visible"].to_numpy() > 0
            r[f"{kp}_false_rate"] = pres[~vis].mean() if (~vis).any() else np.nan
            r[f"{kp}_miss_rate"] = (~pres[vis]).mean() if vis.any() else np.nan
            r[f"{kp}_toggles_per_100"] = 100 * (nxt & (pres[1:] != pres[:-1])).sum() / max(nxt.sum(), 1)
        rows.append(r)
    return pd.DataFrame(rows)
