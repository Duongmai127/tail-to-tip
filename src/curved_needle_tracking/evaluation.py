"""
Evaluation used by scripts/evaluate.py.

One model pass over a split gives a per-frame table (predict_frames); the visibility
decision, including temporal smoothing along each sequence, is made on that table
(decide_visibility), and every metric is computed from it.

Ordered visible shaft, scored for every model on frames with a visible needle:
  poly_*  the model's own ordered output (polyline head, or the decoded shaft fields of arm E1)
  post_*  the ordered shaft decoded from the model's mask + tail / tip heatmaps with the GT
          centerline pipeline (polyline.decode_mask_heatmaps); the only ordered output of the baseline

Coordinates and pixel errors in the table are in reference pixels (cfg.metric_ref_size),
whatever img_size the model runs at.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .dataset import build_dataset, build_loader
from .metrics import GT_VIS_CODES, KP_NAMES, EndpointStats, endpoint_errors, mask_metrics
from .model import build_model, load_checkpoint
from .polyline import POLY_TARGET_KEYS, decode_breaks, decode_fields, decode_mask_heatmaps, frame_metrics, summarize

MASK_KEYS = ("dice", "precision", "recall", "dice_tol", "cl_recall", "cl_precision", "cl_dice")


# ---- model + one pass ------------------------------------------------------------------
def load_model(cfg, checkpoint, device):
    torch.backends.cudnn.benchmark = getattr(cfg, "cudnn_benchmark", False)
    model = build_model(cfg, pretrained=False)
    info = load_checkpoint(checkpoint, model, map_location=device)
    model = model.to(device).eval()
    if getattr(cfg, "channels_last", False):
        model = model.to(memory_format=torch.channels_last)
    return model, info


def _shaft_columns(prefix: str, P, B, E, gt: dict, b: int, s: float, cfg) -> dict:
    """Row entries of one ordered-shaft prediction (points P [K,2], break logits B [K-1], end logits E
    [2,3] or None; px at img_size) against the GT of batch item b; coordinates / metrics in ref px."""
    ok = bool(gt["poly_valid"][b] > 0.5)
    G = gt["poly_points"][b] * s
    Ps = P * s
    row = {f"{prefix}valid": int(ok), f"{prefix}oriented": int(gt["poly_oriented"][b] > 0.5),
           f"{prefix}pts": ";".join(f"{x:.1f},{y:.1f}" for x, y in Ps),
           f"{prefix}breaks": "".join(str(int(v)) for v in decode_breaks(B, cfg.poly_break_thresh,
                                                                          cfg.poly_break_merge)),
           f"{prefix}break_logits": ";".join(f"{v:.2f}" for v in B),
           f"{prefix}p0_x": Ps[0, 0], f"{prefix}p0_y": Ps[0, 1], f"{prefix}pK_x": Ps[-1, 0], f"{prefix}pK_y": Ps[-1, 1],
           f"{prefix}g0_x": G[0, 0] if ok else np.nan, f"{prefix}g0_y": G[0, 1] if ok else np.nan,
           f"{prefix}gK_x": G[-1, 0] if ok else np.nan, f"{prefix}gK_y": G[-1, 1] if ok else np.nan}
    if ok:
        fm = frame_metrics(P, B, E, gt["poly_points"][b], gt["poly_breaks"][b], gt["poly_ends"][b],
                           gt["poly_dense"][b], gt["poly_dense_piece"][b], bool(gt["poly_oriented"][b] > 0.5),
                           cfg.poly_tol_px, cfg.poly_break_tol_px, s, cfg.poly_break_thresh, cfg.poly_break_merge,
                           cfg.curv_near_px)
        row.update({f"{prefix}{k}": v for k, v in fm.items() if not k.endswith("_end_prob")})
        if prefix == "poly_" and "tail_end_prob" in fm:
            row.update(tail_end_prob=fm["tail_end_prob"], tip_end_prob=fm["tip_end_prob"])
    return row


@torch.no_grad()
def predict_frames(model, cfg, split: str, device) -> tuple[pd.DataFrame, object]:
    """
    -> (table with one row per frame in split order, dataset). Columns:
        idx, seq, frame, frame_path
        <kp>_pred_x/_pred_y   heatmap argmax (ref px)      <kp>_peak   heatmap peak (sigmoid)
        <kp>_presence_prob    visibility head probability (nan without a head)
        <kp>_gt_x/_gt_y       GT (ref px, nan if hidden)   <kp>_visible  GT visibility (0/1)
        mask_<metric>         per-frame mask metrics (see metrics.mask_metrics)
    ordered shaft, <src> = poly_ (the model's own ordered output: polyline head, or the decoded shaft
    fields) and post_ (decoded from the mask + heatmaps, every model, with cfg.post_decode); frames
    whose split record has centerline data:
        <src>valid, <src>oriented   GT: a needle is visible / its order is known
        <src>pts ("x,y;..." ref px), <src>breaks ("0101...", decoded with poly_break_thresh /
        poly_break_merge), <src>break_logits (raw), <src>p0_x/_y, <src>pK_x/_y (first / last point),
        <src>g0_x/_y, <src>gK_x/_y (first / last GT point), <src><polyline.frame_metrics key>
        tail_end_prob / tip_end_prob   P(endpoint) of the first / last end (polyline head;
                              presence_source polyline)
    The post_ decoding uses the single-frame visibility rule heatmap peak > presence_thresh (no
    temporal smoothing) to decide which of the predicted tail / tip anchor the shaft.
    """
    ds = build_dataset(cfg, split, augment=False, poly_targets=True)
    loader = build_loader(cfg, ds, shuffle=False, pin_memory=device.type == "cuda")
    s = cfg.metric_ref_size / cfg.img_size
    r = cfg.img_size / cfg.metric_ref_size
    tol, iters = max(1, round(r)), max(10, round(10 * r))
    want_aux = cfg.polyline_head or cfg.shaft_fields
    K = cfg.poly_points
    rows, i0 = [], 0
    for batch in tqdm(loader, desc=f"{split} frames"):
        image = batch["image"].to(device)
        if cfg.channels_last:
            image = image.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", enabled=cfg.amp and device.type == "cuda"):
            out = model(image, return_aux=want_aux)
        mask_l, heat_l, pres_l = out[:3]
        aux = out[3] if want_aux else {}
        pP = pB = pE = None
        if aux.get("poly") is not None:
            poly = aux["poly"]
            pP = poly["points"][-1].float().cpu().numpy()
            pB = poly["breaks"].float().cpu().numpy()
            pE = poly["ends"].float().cpu().numpy() if poly.get("ends") is not None else None   # None: no end types
        elif aux.get("field") is not None:                 # fields only (arm E1): decode without learning
            pP, pB = np.zeros((len(image), K, 2)), np.full((len(image), K - 1), -10.0)
            pP[:] = np.nan
            for b, f in enumerate(aux["field"].float().cpu().numpy()):
                dec = decode_fields(f, K, smooth_px=cfg.field_smooth_px)
                if dec is not None:
                    pP[b], pB[b] = dec
        has_gt = "poly_valid" in batch
        gt = {k: batch[k].numpy() for k in POLY_TARGET_KEYS} if has_gt else None
        pred_bin = (torch.sigmoid(mask_l.float()) > 0.5)[:, 0].cpu().numpy()
        p = torch.sigmoid(heat_l.float())
        B, _, H, W = p.shape
        peak, arg = p.view(B, 2, -1).max(dim=2)
        xy_img = torch.stack([(arg % W).float(), (arg // W).float()], dim=2).cpu().numpy()
        xy = xy_img * s
        peak = peak.cpu().numpy()
        prob = torch.sigmoid(pres_l.float()).cpu().numpy() if pres_l is not None else None
        g = batch["keypoints"].view(-1, 2, 2).numpy() * cfg.img_size * s
        v = batch["kp_valid"].numpy()
        mm = mask_metrics(mask_l, batch["mask"].to(device), tol, iters)
        for b in range(B):
            ann = ds.data[i0 + b]
            row = {"idx": i0 + b, "seq": ann["video_name"], "frame": int(ann["frame_id"]),
                   "frame_path": ann["frame_path"]}
            for k, name in enumerate(KP_NAMES):
                row.update({f"{name}_pred_x": xy[b, k, 0], f"{name}_pred_y": xy[b, k, 1],
                            f"{name}_peak": peak[b, k],
                            f"{name}_presence_prob": prob[b, k] if prob is not None else np.nan,
                            f"{name}_gt_x": g[b, k, 0] if v[b, k] else np.nan,
                            f"{name}_gt_y": g[b, k, 1] if v[b, k] else np.nan,
                            f"{name}_visible": int(v[b, k])})
            row.update({f"mask_{m}": mm[m][b] for m in MASK_KEYS})
            if has_gt:
                if pP is not None:
                    if np.isnan(pP[b]).any():               # E1: nothing decoded -> a point at the image centre
                        pP[b] = cfg.img_size / 2
                    row.update(_shaft_columns("poly_", pP[b], pB[b], pE[b] if pE is not None else None, gt, b, s, cfg))
                if cfg.post_decode:
                    kp = [xy_img[b, k] if peak[b, k] > cfg.presence_thresh else None for k in range(2)]
                    dec = decode_mask_heatmaps(pred_bin[b], kp[0], kp[1], K, cfg.post_smooth_px,
                                               cfg.post_min_piece_px)
                    if dec is None:                          # empty mask: a point at the image centre
                        dec = (np.full((K, 2), cfg.img_size / 2), np.full(K - 1, -10.0),
                               np.tile([-10.0, 10.0, -10.0], (2, 1)))
                    row.update(_shaft_columns("post_", *dec, gt, b, s, cfg))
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
    src = effective_source(df, cfg)
    mode = cfg.visibility_smoothing
    if mode not in ("none", "majority", "hysteresis"):
        raise ValueError(f"visibility_smoothing must be none / majority / hysteresis, got {mode!r}")
    if mode == "hysteresis" and src == "head_and_peak":
        raise ValueError("hysteresis needs one score: use presence_source heatmap or head")
    st = stretches(df)
    for k, name in enumerate(KP_NAMES):
        peak, prob = df[f"{name}_peak"].to_numpy(), df[f"{name}_presence_prob"].to_numpy()
        score = {"head": prob, "polyline": df[f"{name}_end_prob"].to_numpy() if src == "polyline" else None}.get(src, peak)
        if src == "head_and_peak":
            raw = (prob > cfg.presence_thresh) & (peak > cfg.peak_thresh[k])
        elif src == "polyline":
            raw = score > getattr(cfg, "poly_end_thresh", 0.5)
        else:
            raw = score > cfg.presence_thresh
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


def effective_source(df: pd.DataFrame, cfg) -> str:
    """cfg.presence_source, falling back to the heatmap peak when the table lacks the needed scores."""
    src = cfg.presence_source
    if src in ("head", "head_and_peak") and not df["tip_presence_prob"].notna().any():
        return "heatmap"
    if src == "polyline" and "tip_end_prob" not in df:
        return "heatmap"
    return src


def rule_name(cfg, has_head: bool = True, has_poly: bool = True) -> str:
    src = cfg.presence_source
    if (src in ("head", "head_and_peak") and not has_head) or (src == "polyline" and not has_poly):
        src = "heatmap"
    base = {"heatmap": f"heatmap peak > {cfg.presence_thresh}", "head": f"head > {cfg.presence_thresh}",
            "head_and_peak": f"head > {cfg.presence_thresh} and peak > {cfg.peak_thresh}",
            "polyline": f"polyline end type endpoint > {getattr(cfg, 'poly_end_thresh', 0.5)}"}[src]
    sm = {"none": "", "majority": f", majority over {cfg.majority_window} frames",
          "hysteresis": f", hysteresis on > {cfg.hyst_on} / off < {cfg.hyst_off}"}[cfg.visibility_smoothing]
    return base + sm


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
           "visibility_rule": rule_name(cfg, df["tip_presence_prob"].notna().any(), "tip_end_prob" in df)}
    for src in SHAFT_SOURCES:
        if f"{src}valid" in df:
            v = df[df[f"{src}valid"] == 1]
            rows = v[[c for c in v.columns if c.startswith(src) and c[len(src):] not in SHAFT_TEXT_COLS]]
            out.update(summarize(rows.rename(columns=lambda c: c[len(src):]), cfg.poly_tol_px, prefix=src))
    return out


SHAFT_SOURCES = ("poly_", "post_")       # the model's own ordered output; mask + heatmap post-processing
SHAFT_TEXT_COLS = ("valid", "oriented", "pts", "breaks", "break_logits")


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
    for src in SHAFT_SOURCES:
        if f"{src}valid" not in df:
            continue
        # orientation reversals: the first -> last chord turns by > 90 deg between consecutive frames
        # while the GT chord does not (both frames with a visible needle)
        u = df[[f"{src}pK_x", f"{src}pK_y"]].to_numpy() - df[[f"{src}p0_x", f"{src}p0_y"]].to_numpy()
        g = df[[f"{src}gK_x", f"{src}gK_y"]].to_numpy() - df[[f"{src}g0_x", f"{src}g0_y"]].to_numpy()
        val = df[f"{src}valid"].to_numpy() > 0
        ok = nxt & val[1:] & val[:-1]
        rev = ((u[1:] * u[:-1]).sum(1) < 0) & ((g[1:] * g[:-1]).sum(1) >= 0)
        out[f"{src}pairs"] = int(ok.sum())
        out[f"{src}reversals"] = int((ok & rev).sum())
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
    for src in SHAFT_SOURCES:
        if f"{src}pairs" in per_seq:
            out[f"{src}reversals_per_100_pairs"] = 100 * tot[f"{src}reversals"] / max(tot[f"{src}pairs"], 1)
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
                                                           "poly_end_thresh")},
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
