"""
Quantitative summaries (Step 5), per model:
  metrics.csv                       leave-one-video-out AUROC / AP per video and layer (+ mean rows)
  summary_plots/auroc_vs_layer.png  mean (and IQR over held-out videos) AUROC and AP vs layer
  summary_plots/cosine_hist.png     needle-needle vs needle-background cosine; sim to prototype
  summary_plots/umap_L<l>.png       needle / background;  umap_videos_L<l>.png  one panel per video
and <out_dir>/summary_plots/auroc_vs_layer_models.png when several models have metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from . import prototypes as protos
from .cache import Frame, load_frames, model_layers
from .config import DinoVizConfig
from .data import BACKGROUND, NEEDLE, frames_table
from .plotting import GRID, SERIES, TEXT2, nudge, plt, save

C_BG, C_NEEDLE = SERIES[0], SERIES[1]
SCORES = {"sim_global": "cos to needle prototype", "contrast": "max sim parts - max sim background"}


def lovo(cfg: DinoVizConfig, model: str, frames: list[Frame], layers: list[int]) -> pd.DataFrame:
    videos = sorted({f.video_key for f in frames})
    vid_name = {f.video_key: f.video_id for f in frames}
    rows = []
    if len(videos) < 2:
        print("leave-one-video-out needs >= 2 videos; skipping AUROC / AP")
        return pd.DataFrame()
    for l in layers:
        P = protos.load(cfg, model, l)
        for v in videos:
            g, parts, bg = (P[f"lovo/{v}/{k}"] for k in ("global", "parts", "bg"))
            sc = {"sim_global": [], "contrast": []}
            ys = []
            vf = [f for f in frames if f.video_key == v]
            for fr in vf:
                f = fr.feats(l)
                lab = fr.labels(cfg.needle_cov_thresh).ravel()
                keep = lab != -1
                f = f[keep]
                ys.append(lab[keep] == NEEDLE)
                sc["sim_global"].append(f @ g)
                sc["contrast"].append((f @ parts.T).max(1) - (f @ bg.T).max(1))
            y = np.concatenate(ys)
            for name, s in sc.items():
                s = np.concatenate(s)
                ok = 0 < y.sum() < len(y)
                rows.append({"model": model, "layer": l, "video_id": vid_name[v], "video_key": v,
                             "score": name, "n_frames": len(vf), "n_needle": int(y.sum()),
                             "n_background": int((~y).sum()), "prevalence": float(y.mean()),
                             "auroc": float(roc_auc_score(y, s)) if ok else np.nan,
                             "ap": float(average_precision_score(y, s)) if ok else np.nan})
    df = pd.DataFrame(rows)
    mean = (df.groupby(["model", "layer", "score"], as_index=False)
              .agg(auroc=("auroc", "mean"), ap=("ap", "mean"), prevalence=("prevalence", "mean"),
                   n_frames=("n_frames", "sum"), n_needle=("n_needle", "sum"),
                   n_background=("n_background", "sum")))
    mean["video_id"] = mean["video_key"] = "__mean__"
    return pd.concat([df, mean[df.columns]], ignore_index=True)


def plot_auroc(df: pd.DataFrame, path, title: str, dpi: int, by: str = "score") -> None:
    per = df[df["video_key"] != "__mean__"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), sharex=True, layout="constrained")
    for m_i, metric in enumerate(("auroc", "ap")):
        a = ax[m_i]
        ends = []
        for i, (key, g) in enumerate(per.groupby(by, sort=False)):
            s = g.groupby("layer")[metric]
            x = np.array(sorted(g["layer"].unique()))
            mean, q1, q3 = s.mean().loc[x], s.quantile(0.25).loc[x], s.quantile(0.75).loc[x]
            a.fill_between(x, q1, q3, color=SERIES[i], alpha=0.15, lw=0)
            a.plot(x, mean, "-o", color=SERIES[i], lw=2, ms=8, mec="white", mew=2,
                   label=SCORES.get(key, key))
            ends.append((x[-1], mean.iloc[-1]))
            a.set_xticks(x)
        lo, hi = a.get_ylim()
        for (xe, ye), yl in zip(ends, nudge([e[1] for e in ends], 0.06 * (hi - lo))):
            a.annotate(f"{ye:.3f}", (xe, yl), xytext=(8, 0), textcoords="offset points", va="center",
                       color=TEXT2, fontsize=8, annotation_clip=False)
        a.set_xlabel("layer (block)")
        a.set_ylabel({"auroc": "AUROC", "ap": "average precision"}[metric])
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_title({"auroc": "AUROC (held-out video)", "ap": "AP (held-out video)"}[metric], loc="left")
    prev = per.groupby("video_key")["prevalence"].first().mean()
    ax[1].axhline(prev, color="#9a9a9a", lw=1, ls="--")
    ax[1].annotate(f"chance = needle prevalence {prev:.3f}", (ax[1].get_xlim()[0], prev), xytext=(4, 4),
                   textcoords="offset points", color=TEXT2, fontsize=8)
    ax[0].legend(loc="lower right")
    fig.suptitle(f"{title}: mean over held-out videos, band = IQR across videos", x=0.01, ha="left",
                 color=TEXT2)
    save(fig, path, dpi)


def _pairs(pool: protos.Pool, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """needle-needle pairs from different frames; needle-background pairs from the same frame."""
    ni = np.flatnonzero(pool.is_needle)
    bi = np.flatnonzero(~pool.is_needle)
    x = pool.x
    a, b = rng.choice(ni, n), rng.choice(ni, n)
    ok = pool.frame[a] != pool.frame[b]
    nn = (x[a[ok]] * x[b[ok]]).sum(1).cpu().numpy()
    a = rng.choice(ni, n)
    bg_by_frame = pd.Series(bi).groupby(pool.frame[bi]).apply(np.asarray).to_dict()
    b = np.array([rng.choice(bg_by_frame[pool.frame[i]]) if pool.frame[i] in bg_by_frame else -1 for i in a])
    ok = b >= 0
    nb = (x[a[ok]] * x[b[ok]]).sum(1).cpu().numpy()
    return nn, nb


def hist_and_umap(cfg: DinoVizConfig, model: str, frames: list[Frame], layers: list[int], device) -> None:
    import umap
    out = cfg.model_dir(model) / "summary_plots"
    rng = np.random.default_rng(cfg.seed)
    n = len(layers)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 6.6), squeeze=False, layout="constrained")
    bins = np.linspace(-0.2, 1.0, 61)
    for j, l in enumerate(layers):
        pool = protos.gather(frames, l, cfg, device)
        P = protos.load(cfg, model, l)
        nn, nb = _pairs(pool, cfg.hist_pairs, rng)
        s = (pool.x @ torch.from_numpy(P["global"]).to(pool.x.device)).cpu().numpy()
        for row, (vals_n, vals_b, xl) in enumerate(((nn, nb, "patch-patch cosine"),
                                                     (s[pool.is_needle], s[~pool.is_needle],
                                                      "cosine to needle prototype"))):
            a = ax[row, j]
            a.hist(vals_b, bins, density=True, histtype="step", lw=2, color=C_BG,
                   label="needle-background (same frame)" if row == 0 else "background patches")
            a.hist(vals_n, bins, density=True, histtype="step", lw=2, color=C_NEEDLE,
                   label="needle-needle (different frames)" if row == 0 else "needle patches")
            a.set_xlabel(xl)
            a.set_yticks([])
            a.set_title(f"L{l}", loc="left")
            if j == 0:
                a.legend(loc="upper left", fontsize=8)
        # UMAP
        ni, bi = np.flatnonzero(pool.is_needle), np.flatnonzero(~pool.is_needle)
        ni = rng.choice(ni, min(cfg.umap_needle, len(ni)), replace=False)
        bi = rng.choice(bi, min(cfg.umap_background, len(bi)), replace=False)
        idx = np.concatenate([bi, ni])
        emb = umap.UMAP(n_neighbors=cfg.umap_neighbors, metric="cosine", random_state=cfg.seed,
                        min_dist=0.1).fit_transform(pool.x[torch.from_numpy(idx).to(pool.x.device)].cpu().numpy())
        isn = pool.is_needle[idx]
        vid = pool.video[idx]
        f2, a2 = plt.subplots(figsize=(6.5, 6), layout="constrained")
        a2.scatter(*emb[~isn].T, s=2, c=C_BG, alpha=0.35, lw=0, label=f"background ({(~isn).sum()})")
        a2.scatter(*emb[isn].T, s=3, c=C_NEEDLE, alpha=0.7, lw=0, label=f"needle ({isn.sum()})")
        a2.set_xticks([]), a2.set_yticks([])
        a2.legend(loc="upper left", markerscale=4)
        a2.set_title(f"{model}  L{l}  UMAP (cosine) of sampled patch tokens", loc="left")
        save(f2, out / f"umap_L{l:02d}.png", cfg.dpi)
        vids = sorted(set(vid))
        nc = int(np.ceil(np.sqrt(len(vids))))
        nr = int(np.ceil(len(vids) / nc))
        f3, a3 = plt.subplots(nr, nc, figsize=(2.1 * nc, 2.2 * nr), squeeze=False, layout="constrained")
        for k, v in enumerate(vids):
            a = a3.ravel()[k]
            a.scatter(*emb.T, s=0.5, c="#d9d9d9", lw=0)
            m = vid == v
            a.scatter(*emb[m & ~isn].T, s=1.5, c=C_BG, lw=0)
            a.scatter(*emb[m & isn].T, s=2.5, c=C_NEEDLE, lw=0)
            a.set_title(v[-28:], fontsize=6, loc="left")
            a.set_xticks([]), a.set_yticks([])
        for k in range(len(vids), nr * nc):
            a3.ravel()[k].axis("off")
        f3.suptitle(f"{model}  L{l}  UMAP per video: gray = all other videos, blue = this video's background, "
                    f"orange = this video's needle", x=0.01, ha="left", color=TEXT2)
        save(f3, out / f"umap_videos_L{l:02d}.png", cfg.dpi)
    fig.suptitle(f"{model}: top, cosine between patch pairs; bottom, cosine to the global needle prototype "
                 f"(density)", x=0.01, ha="left", color=TEXT2)
    save(fig, out / "cosine_hist.png", cfg.dpi)


def run(cfg: DinoVizConfig, model: str, device, umap_too: bool = True) -> pd.DataFrame:
    table = frames_table(cfg)
    frames = load_frames(cfg, model, table)
    layers = model_layers(frames)
    df = lovo(cfg, model, frames, layers)
    out = cfg.model_dir(model)
    if len(df):
        df.to_csv(out / "metrics.csv", index=False)
        plot_auroc(df, out / "summary_plots" / "auroc_vs_layer.png", model, cfg.dpi)
        m = df[df["video_key"] == "__mean__"]
        print(m[["layer", "score", "auroc", "ap", "prevalence"]].to_string(index=False))
    if umap_too:
        hist_and_umap(cfg, model, frames, layers, device)
    return df


def compare_models(cfg: DinoVizConfig) -> None:
    dfs = [pd.read_csv(p) for m in cfg.models if (p := cfg.model_dir(m) / "metrics.csv").exists()]
    if len(dfs) < 2:
        return
    df = pd.concat(dfs)
    df = df[df["score"] == "sim_global"]
    plot_auroc(df, cfg.root / "summary_plots" / "auroc_vs_layer_models.png",
               "cos to needle prototype, by model", cfg.dpi, by="model")
