"""
One PDF with every evaluation result of one or more training runs.

    # one run (default: the config's output_dir)
    python scripts/report_pdf.py --config configs/local/local.yaml

    # several runs side by side (e.g. step 0 vs step 1)
    python scripts/report_pdf.py --run baseline=outputs/baseline_eligible \
        --run step1=outputs/step1_focal --out outputs/compare_step0_step1.pdf

Per run it reads (from scripts/train.py, evaluate.py and eval_sequences.py):
    <run>/config.yaml, <run>/history.csv
    <run>/<split>_eval/{summary_metrics.json, per_sample_metrics.csv, qualitative/*/*.png}
    <run>/<split>_sequences/{summary.json, per_frame.csv, per_sequence.csv}
Missing pieces are skipped (listed on the first page).

Pages
    1  overview: runs, best epoch, settings, split sizes
    2  headline metrics table (frame level + temporal), one column per run
    3  training curves (train vs val for one run; val per run for several)
    4  endpoint outcomes by GT visibility (both / tail only / tip only / none)
    5  keypoint error distributions (both visible vs single endpoint)
    6  heatmap peak confidence for visible vs hidden endpoints (presence threshold)
    7  per-sequence results
    8+ tip timelines per sequence: error, hidden-tip spans, false tips, identity errors
    .. qualitative figures from evaluate.py (identity errors, worst, random)
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

# ---- style: reference palette (dataviz skill), light mode ---------------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]          # categorical slots 1-3, fixed order
TEXT, TEXT2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d3"
PAGE = (11.69, 8.27)                                 # A4 landscape, inches
GROUPS = ["both", "tail_only", "tip_only", "none"]
GROUP_LABEL = {"both": "both visible", "tail_only": "tail only", "tip_only": "tip only", "none": "none"}

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 8.5,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "legend.frameon": False, "figure.facecolor": "white",
})


# ---- loading ---------------------------------------------------------------------------
class Run:
    def __init__(self, name: str, path: Path, split: str):
        self.name, self.path, self.split = name, Path(path), split
        self.missing: list[str] = []
        self.cfg = self._yaml("config.yaml") or {}
        # a re-evaluated checkpoint (e.g. another visibility rule) has the settings it ran with here
        ev_cfg = self.path / f"{split}_eval" / "eval_config.yaml"
        if ev_cfg.exists():
            self.cfg = {**self.cfg, **yaml.safe_load(ev_cfg.read_text())}
            self.missing = [m for m in self.missing if not m.endswith("config.yaml")]
        self.history = self._csv("history.csv")
        ev, sq = self.path / f"{split}_eval", self.path / f"{split}_sequences"
        self.summary = self._json(ev / "summary_metrics.json") or {}
        self.samples = self._csv(ev / "per_sample_metrics.csv")
        self.qual_dir = ev / "qualitative"
        self.seq_summary = (self._json(sq / "summary.json") or {}).get("temporal", {})
        self.frames = self._csv(sq / "per_frame.csv")
        self.per_seq = self._csv(sq / "per_sequence.csv")
        if self.samples is not None:                   # sequence of each sample via the split JSON
            split_json = self.cfg.get(f"{split}_json")
            if split_json and Path(split_json).exists():
                m = {r["frame_path"]: r["video_name"] for r in json.loads(Path(split_json).read_text())}
                self.samples["seq"] = self.samples["frame_path"].map(m)

    def _p(self, p) -> Path:
        p = Path(p)
        return p if p.is_absolute() or p.exists() else self.path / p

    def _yaml(self, p):
        p = self._p(p)
        if p.exists():
            return yaml.safe_load(p.read_text())
        self.missing.append(str(p))

    def _json(self, p):
        p = self._p(p)
        if p.exists():
            return json.loads(p.read_text())
        self.missing.append(str(p))

    def _csv(self, p):
        p = self._p(p)
        if p.exists():
            return pd.read_csv(p)
        self.missing.append(str(p))

    @property
    def best_epoch(self):
        h = self.history
        return None if h is None or h.empty else int(h.loc[h["val_score"].idxmax(), "epoch"])


# ---- helpers -----------------------------------------------------------------------------
def new_page(title: str, subtitle: str = ""):
    fig = plt.figure(figsize=PAGE)
    fig.text(0.04, 0.955, title, fontsize=14, fontweight="bold", color=TEXT)
    if subtitle:
        fig.text(0.04, 0.925, subtitle, fontsize=9, color=TEXT2)
    return fig


def run_colors(runs):
    return {r.name: SERIES[i % len(SERIES)] for i, r in enumerate(runs)}


def legend_for(fig, labels_colors, y=0.905):
    handles = [Line2D([], [], color=c, lw=2.5) for _, c in labels_colors]
    fig.legend(handles, [l for l, _ in labels_colors], loc="upper right", bbox_to_anchor=(0.97, y + 0.06),
               ncol=len(labels_colors), fontsize=8.5)


def pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def num(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def draw_table(ax, rows, col_labels, col_widths=None, section_rows=()):
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=col_labels, loc="upper left", cellLoc="left",
                 colLoc="left", colWidths=col_widths)
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.25)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_text_props(fontweight="bold", color=TEXT)
            cell.set_facecolor("#f3f2ef")
        elif r - 1 in section_rows:
            cell.set_text_props(fontweight="bold", color=TEXT2)
            cell.set_facecolor("#fafaf8")
    return t


# ---- pages ---------------------------------------------------------------------------------
def page_overview(pdf, runs, split, splits_summary):
    fig = new_page("Evaluation report", f"split: {split}  ·  runs: {', '.join(r.name for r in runs)}")
    ax = fig.add_axes([0.04, 0.50, 0.92, 0.38])
    keys = [("checkpoint dir", lambda r: str(r.path)),
            ("best epoch / epochs run", lambda r: f"{r.best_epoch} / {len(r.history)}" if r.history is not None else "–"),
            ("best val score", lambda r: num(r.history["val_score"].max(), 4) if r.history is not None else "–"),
            ("train / val json", lambda r: f"{r.cfg.get('train_json')}  /  {r.cfg.get('val_json')}"),
            ("encoder · img size · batch · lr", lambda r: f"{r.cfg.get('encoder_name')} · {r.cfg.get('img_size')} · "
                                                         f"{r.cfg.get('batch_size')} · {r.cfg.get('lr')}"),
            ("heatmap σ tail / tip", lambda r: f"{r.cfg.get('tail_sigma')} / {r.cfg.get('tip_sigma')}"),
            ("keypoint loss", lambda r: (f"focal (α={r.cfg.get('focal_alpha')}, β={r.cfg.get('focal_beta')}) "
                                         f"× {r.cfg.get('kp_focal_weight')}") if r.cfg.get("kp_loss") == "focal"
                                        else f"weighted MSE × {r.cfg.get('kp_heatmap_weight')} "
                                             f"(pos weight {r.cfg.get('kp_heatmap_pos_weight')})"),
            ("visibility head · decides visibility", lambda r: f"{'on' if r.cfg.get('presence_head') else 'off'} "
                                                               f"(× {r.cfg.get('presence_weight', '–')}) · "
                                                               f"{r.cfg.get('presence_source', 'heatmap')}"
                                                               + (f" (peak > {r.cfg.get('peak_thresh')} tail, tip)"
                                                                  if r.cfg.get('presence_source') == 'head_and_peak' else "")),
            ("false-end penalty · σ", lambda r: f"{r.cfg.get('false_end_weight', 0)} · {r.cfg.get('false_end_sigma', '–')}"),
            ("ellipse regularizer", lambda r: "off" if (r.cfg.get("ell_start_epoch", 0) or 0) >= (r.cfg.get("epochs") or 0)
                                              else f"from epoch {r.cfg.get('ell_start_epoch')}"),
            ("gauss noise std range · p", lambda r: f"{r.cfg.get('gauss_noise_std_range', 'albumentations default')} · "
                                                    f"{r.cfg.get('gauss_noise_p')}"),
            ("centerline targets", lambda r: str(r.cfg.get("centerline_targets", False))),
            ("presence threshold", lambda r: str(r.cfg.get("presence_thresh")))]
    rows = [[k] + [textwrap.shorten(str(f(r)), 70) for r in runs] for k, f in keys]
    draw_table(ax, rows, ["setting"] + [r.name for r in runs],
               col_widths=[0.22] + [0.78 / len(runs)] * len(runs))

    if splits_summary:
        ax2 = fig.add_axes([0.04, 0.20, 0.55, 0.22])
        s = splits_summary["splits"]
        rows = [[n, s[n]["frames"], s[n]["sequences"], s[n]["tip_visible"], s[n]["tail_visible"], s[n]["not_oriented"]]
                for n in ("train", "val", "test") if n in s]
        draw_table(ax2, rows, ["split", "frames", "sequences", "tip visible", "tail visible", "no endpoint visible"])
        fig.text(0.04, 0.44, "Data split (splits/eligible/summary.json)", fontsize=10, fontweight="bold")
    missing = [m for r in runs for m in r.missing]
    if missing:
        fig.text(0.62, 0.42, "Not found (pages skipped):\n" + "\n".join(textwrap.shorten(m, 60) for m in missing[:12]),
                 fontsize=7.5, color=TEXT2, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def headline_rows(r: Run):
    s, t, f = r.summary, r.seq_summary, r.frames
    n_tip_hidden = int((f["tip_visible"] == 0).sum()) if f is not None else None
    n_tail_hidden = int((f["tail_visible"] == 0).sum()) if f is not None else None
    sections = [
        ("Segmentation", [
            ("Dice", num(s.get("dice"), 4)),
            ("precision / recall", f"{num(s.get('mask_precision'), 3)} / {num(s.get('mask_recall'), 3)}"),
            ("Dice with 1-px edge tolerance", num(s.get("mask_dice_tol"), 4)),
            ("centerline Dice (clDice) / centerline recall", f"{num(s.get('mask_cl_dice'), 4)} / {num(s.get('mask_cl_recall'), 4)}")]),
        ("Correct keypoints (visible GT; a miss counts as wrong)", [
            ("tail within 2 / 4 / 8 / 15 px (PCK)", " / ".join(pct(s.get(f"tail_pck@{t}")) for t in (2, 4, 8, 15))),
            ("tip within 2 / 4 / 8 / 15 px (PCK)", " / ".join(pct(s.get(f"tip_pck@{t}")) for t in (2, 4, 8, 15))),
            ("tail within 2 / 4 / 8 / 15 px, visibility known (localization only)",
             " / ".join(pct(s.get(f"tail_pck_loc@{t}")) for t in (2, 4, 8, 15))),
            ("tip within 2 / 4 / 8 / 15 px, visibility known (localization only)",
             " / ".join(pct(s.get(f"tip_pck_loc@{t}")) for t in (2, 4, 8, 15))),
            (f"tail precision / recall / F1 (within {num(s.get('tail_tol_px'), 0)} px)",
             f"{pct(s.get('tail_precision'))} / {pct(s.get('tail_recall'))} / {pct(s.get('tail_f1'))}"),
            (f"tip precision / recall / F1 (within {num(s.get('tip_tol_px'), 0)} px)",
             f"{pct(s.get('tip_precision'))} / {pct(s.get('tip_recall'))} / {pct(s.get('tip_f1'))}")]),
        ("Keypoint position (px of a 512-px input)", [
            ("tail error, both visible  (mean / median)", f"{num(s.get('tail_px_err_both'))} / {num(s.get('tail_px_err_both_med'))}"),
            ("tail error, tail only     (mean / median)", f"{num(s.get('tail_px_err_single'))} / {num(s.get('tail_px_err_single_med'))}"),
            ("tip error, both visible   (mean / median)", f"{num(s.get('tip_px_err_both'))} / {num(s.get('tip_px_err_both_med'))}"),
            ("tip error, tip only       (mean / median)", f"{num(s.get('tip_px_err_single'))} / {num(s.get('tip_px_err_single_med'))}")]),
        ("Identity (tip / tail mix-ups)", [
            ("flip rate (both visible)", pct(s.get("flip_rate"))),
            ("identity error rate (all frames)", pct(s.get("identity_error_rate"))),
            (f"identity error rate (one endpoint visible, n={s.get('n_single_endpoint', '–')})", pct(s.get("identity_error_rate_single"))),
            ("tip placed on the tail", pct(s.get("tip_on_other_rate"))),
            ("tail placed on the tip", pct(s.get("tail_on_other_rate")))]),
        ("Visibility", [
            (f"false tip (tip hidden, n={n_tip_hidden})", pct(s.get("tip_false_rate"))),
            (f"false tail (tail hidden, n={n_tail_hidden})", pct(s.get("tail_false_rate"))),
            ("missed tip (tip visible)", pct(s.get("tip_miss_rate"))),
            ("missed tail (tail visible)", pct(s.get("tail_miss_rate"))),
            ("presence accuracy tail / tip", f"{pct(s.get('tail_presence_acc'))} / {pct(s.get('tip_presence_acc'))}")]),
        ("Temporal (consecutive frames)", [
            ("identity episodes per 1000 frames", num(t.get("identity_episodes_per_1000_frames"))),
            ("longest identity episode (frames)", str(t.get("identity_episode_len_max", "–"))),
            ("jitter beyond true motion, tail / tip (px)", f"{num(t.get('tail_jitter_px_mean'))} / {num(t.get('tip_jitter_px_mean'))}"),
            ("tip visibility toggles / 100 pairs: predicted vs GT",
             f"{num(t.get('tip_presence_toggles_per_100_pairs'))} vs {num(t.get('tip_gt_visibility_toggles_per_100_pairs'))}"),
            ("tail visibility toggles / 100 pairs: predicted vs GT",
             f"{num(t.get('tail_presence_toggles_per_100_pairs'))} vs {num(t.get('tail_gt_visibility_toggles_per_100_pairs'))}")]),
    ]
    return sections


def page_headline(pdf, runs, split):
    fig = new_page("Headline metrics", f"{split} split · frame-level from evaluate.py, temporal from eval_sequences.py")
    per_run = [headline_rows(r) for r in runs]
    rows, section_rows = [], []
    for si, (sec, items) in enumerate(per_run[0]):
        section_rows.append(len(rows))
        rows.append([sec] + [""] * len(runs))
        for ii, (label, _) in enumerate(items):
            rows.append(["   " + label] + [pr[si][1][ii][1] for pr in per_run])
    ax = fig.add_axes([0.04, 0.02, 0.92, 0.88])
    t = draw_table(ax, rows, ["metric"] + [r.name for r in runs],
                   col_widths=[0.46] + [0.54 / len(runs)] * len(runs), section_rows=section_rows)
    if len(rows) > 30:                                   # keep the long table on the page
        t.set_fontsize(7)
        t.scale(1, 0.82)
    pdf.savefig(fig)
    plt.close(fig)


def page_curves(pdf, runs):
    runs = [r for r in runs if r.history is not None]
    if not runs:
        return
    single = len(runs) == 1
    fig = new_page("Training curves",
                   "train vs val (dashed line: best epoch)" if single else "validation curves per run (dashed: best epoch)")
    panels = [("loss", "loss", True), ("dice", "Dice", True), ("presence_acc", "presence accuracy", True),
              ("mean_px_err", "keypoint px error", True), ("identity_error_rate", "identity error rate", False),
              ("tip_false_rate", "false tip rate (tip hidden)", False), ("tail_false_rate", "false tail rate (tail hidden)", False),
              ("tip_miss_rate", "missed tip rate", False), ("score", "val score (checkpoint selection)", False)]
    optional = [("kp_f1_mean", "keypoint F1 (mean of tail, tip)", False),
                ("mask_dice_tol", "Dice with 1-px edge tolerance", False),
                ("mask_cl_dice", "centerline Dice (clDice)", False)]
    panels += [p for p in optional if any(f"val_{p[0]}" in r.history for r in runs)]
    colors = run_colors(runs)
    n_rows = -(-len(panels) // 3)
    gs = fig.add_gridspec(n_rows, 3, left=0.06, right=0.97, top=0.86, bottom=0.06, hspace=0.55, wspace=0.25)
    for i, (key, title, has_train) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        for r in runs:
            h = r.history
            vcol = "val_score" if key == "score" else f"val_{key}"
            if vcol in h:
                ax.plot(h["epoch"], h[vcol], color=SERIES[1] if single else colors[r.name])
            if single and has_train and f"train_{key}" in h:
                ax.plot(h["epoch"], h[f"train_{key}"], color=SERIES[0])
            if r.best_epoch is not None:
                ax.axvline(r.best_epoch, color=TEXT2 if single else colors[r.name], lw=0.8, ls="--")
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch")
    if single:
        legend_for(fig, [("train", SERIES[0]), ("val", SERIES[1])])
    else:
        legend_for(fig, [(r.name, colors[r.name]) for r in runs])
    pdf.savefig(fig)
    plt.close(fig)


def group_rate(f: pd.DataFrame, col: str):
    out = {}
    for g in GROUPS:
        x = f.loc[f["gt_visible"] == g, col].dropna()
        out[g] = (x.mean(), len(x)) if len(x) else (np.nan, 0)
    return out


def page_by_visibility(pdf, runs):
    runs = [r for r in runs if r.frames is not None]
    if not runs:
        return
    fig = new_page("Endpoint outcomes by GT visibility",
                   "share of frames in each visibility group; n under each group = frames where the outcome is defined")
    metrics = [("identity_error", "identity error"), ("tip_false", "false tip (tip hidden)"),
               ("tail_false", "false tail (tail hidden)"), ("tip_miss", "missed tip (tip visible)"),
               ("tail_miss", "missed tail (tail visible)"), ("tip_present", "tip predicted present")]
    colors = run_colors(runs)
    gs = fig.add_gridspec(2, 3, left=0.06, right=0.97, top=0.84, bottom=0.08, hspace=0.55, wspace=0.25)
    w = 0.8 / len(runs)
    for i, (col, title) in enumerate(metrics):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        ymax = 0
        for j, r in enumerate(runs):
            rates = group_rate(r.frames, col)
            xs = np.arange(len(GROUPS)) + (j - (len(runs) - 1) / 2) * w
            vals = [rates[g][0] for g in GROUPS]
            ax.bar(xs, np.nan_to_num(vals), width=w * 0.92, color=colors[r.name], edgecolor="white", linewidth=1)
            for x, g, v in zip(xs, GROUPS, vals):
                if not np.isnan(v):
                    ax.text(x, v, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=7, color=TEXT)
            if j == 0:
                counts = [rates[g][1] for g in GROUPS]
            ymax = max(ymax, np.nanmax(np.r_[vals, 0]))
        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels([f"{GROUP_LABEL[g]}\nn={n}" for g, n in zip(GROUPS, counts)], fontsize=7.5)
        ax.set_ylim(0, min(max(ymax * 1.25, 0.05), 1.12))
        ax.set_yticks([t for t in ax.get_yticks() if t <= 1.0001])
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    if len(runs) > 1:
        legend_for(fig, [(r.name, colors[r.name]) for r in runs])
    pdf.savefig(fig)
    plt.close(fig)


def page_error_dist(pdf, runs, clip=30.0):
    runs = [r for r in runs if r.frames is not None]
    if not runs:
        return
    fig = new_page("Keypoint error distributions",
                   f"cumulative share of frames below an error (px of a 512-px input), x clipped at {clip:.0f} px; "
                   "only frames where the keypoint is visible and predicted")
    colors = run_colors(runs)
    gs = fig.add_gridspec(2, 2, left=0.07, right=0.97, top=0.84, bottom=0.08, hspace=0.4, wspace=0.18)
    for i, kp in enumerate(("tail", "tip")):
        for j, (grp, label) in enumerate((("both", "both endpoints visible"),
                                          (f"{kp}_only", f"only the {kp} visible"))):
            ax = fig.add_subplot(gs[i, j])
            for r in runs:
                e = r.frames.loc[r.frames["gt_visible"] == grp, f"{kp}_err_px"].dropna().to_numpy()
                if not len(e):
                    continue
                xs = np.sort(e)
                ax.plot(np.minimum(xs, clip), np.arange(1, len(xs) + 1) / len(xs), color=colors[r.name],
                        drawstyle="steps-post")
                beyond = (e > clip).mean()
                ax.text(0.98, 0.04 + 0.07 * runs.index(r), f"{r.name}: n={len(e)}, median {np.median(e):.1f} px, "
                        f"{100 * beyond:.1f}% > {clip:.0f} px", transform=ax.transAxes, ha="right", fontsize=7,
                        color=TEXT2)
            ax.set_xlim(0, clip)
            ax.set_ylim(0, 1.01)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            ax.set_title(f"{kp} · {label}", loc="left")
            ax.set_xlabel("error (px)")
    if len(runs) > 1:
        legend_for(fig, [(r.name, colors[r.name]) for r in runs])
    pdf.savefig(fig)
    plt.close(fig)


def page_peaks(pdf, runs, thresh_default=0.5):
    runs = [r for r in runs if r.frames is not None]
    if not runs:
        return
    fig = new_page("Heatmap peak confidence",
                   "peak of the sigmoid heatmap per frame, split by GT visibility; the dashed line is the presence "
                   "threshold (peaks above it count as 'present')")
    gs = fig.add_gridspec(len(runs), 2, left=0.07, right=0.97, top=0.84, bottom=0.08, hspace=0.5, wspace=0.18)
    bins = np.linspace(0, 1, 41)
    for i, r in enumerate(runs):
        th = r.cfg.get("presence_thresh", thresh_default)
        for j, kp in enumerate(("tail", "tip")):
            ax = fig.add_subplot(gs[i, j])
            f = r.frames
            for k, (vis, label) in enumerate(((1, "visible in GT"), (0, "hidden in GT"))):
                col = (f"{kp}_presence_prob" if f"{kp}_presence_prob" in f and f[f"{kp}_presence_prob"].notna().any()
                       else f"{kp}_peak")
                x = f.loc[f[f"{kp}_visible"] == vis, col].dropna().to_numpy()
                if len(x):
                    ax.hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), histtype="step",
                            color=SERIES[k], linewidth=1.6, label=f"{label} (n={len(x)})")
            ax.axvline(th, color=TEXT2, ls="--", lw=0.9)
            src = "visibility head" if col.endswith("presence_prob") else "heatmap peak"
            ax.set_title(f"{r.name} · {kp} ({src})", loc="left")
            ax.set_xlabel("probability" if src == "visibility head" else "peak value")
            ax.set_ylabel("share of frames")
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            ax.legend(fontsize=7.5, loc="upper center")
    pdf.savefig(fig)
    plt.close(fig)


def page_per_sequence(pdf, runs):
    runs = [r for r in runs if r.per_seq is not None]
    if not runs:
        return
    seqs = sorted(set().union(*[set(r.per_seq["seq"]) for r in runs]))
    fig = new_page("Per-sequence results", "one row per sequence of the split")
    colors = run_colors(runs)
    panels = [("dice", "Dice", False), ("identity_error_rate", "identity error rate", True),
              ("tip_false_rate", "false tip rate", True), ("tip_miss_rate", "missed tip rate", True),
              ("tip_jitter_px_mean", "tip jitter (px)", False), ("frames", "frames", False)]
    gs = fig.add_gridspec(1, len(panels), left=0.17, right=0.98, top=0.84, bottom=0.07, wspace=0.12)
    h = 0.8 / len(runs)
    for i, (col, title, is_rate) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        for j, r in enumerate(runs):
            if col == "dice":
                if r.samples is None or "seq" not in r.samples:
                    continue
                vals = r.samples.groupby("seq")["dice"].mean().reindex(seqs)
            else:
                vals = r.per_seq.set_index("seq")[col].reindex(seqs) if col in r.per_seq else None
            if vals is None:
                continue
            ys = np.arange(len(seqs)) + (j - (len(runs) - 1) / 2) * h
            ax.barh(ys, np.nan_to_num(vals.to_numpy(float)), height=h * 0.9, color=colors[r.name],
                    edgecolor="white", linewidth=0.8)
        ax.set_yticks(range(len(seqs)))
        ax.set_yticklabels(short_names(seqs) if i == 0 else [])
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        if ax.get_xlim()[1] <= 0:
            ax.set_xlim(0, 0.05 if is_rate else 1)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        if is_rate:
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    if len(runs) > 1:
        legend_for(fig, [(r.name, colors[r.name]) for r in runs])
    pdf.savefig(fig)
    plt.close(fig)


def short_names(seqs):
    """Sequence name without the session folder; the session is kept only where names repeat."""
    last = [s.split("/")[-1] for s in seqs]
    return [n if last.count(n) == 1 else f"{s.split('/')[0][:12]}/{n}" for s, n in zip(seqs, last)]


def broken(frames: np.ndarray, y: np.ndarray):
    """Insert NaN where frame numbers jump, so lines do not bridge gaps."""
    fx, fy = [], []
    for k in range(len(frames)):
        if k and frames[k] != frames[k - 1] + 1:
            fx.append(np.nan)
            fy.append(np.nan)
        fx.append(frames[k])
        fy.append(y[k])
    return np.asarray(fx, float), np.asarray(fy, float)


def pages_timelines(pdf, runs, per_page=5, clip=40.0):
    runs = [r for r in runs if r.frames is not None]
    if not runs:
        return
    colors = run_colors(runs)
    seqs = sorted(set().union(*[set(r.frames["seq"]) for r in runs]))
    for p0 in range(0, len(seqs), per_page):
        fig = new_page("Tip over time",
                       f"tip error (px, clipped at {clip:.0f}) per frame; grey bands: tip hidden in GT; "
                       "ticks above: false tip (predicted while hidden); x: identity error; gaps = frames not in the split")
        chunk = seqs[p0:p0 + per_page]
        gs = fig.add_gridspec(len(chunk), 1, left=0.07, right=0.97, top=0.86, bottom=0.06, hspace=0.55)
        for i, s in enumerate(chunk):
            ax = fig.add_subplot(gs[i, 0])
            ref = runs[0].frames[runs[0].frames["seq"] == s].sort_values("frame")
            fr = ref["frame"].to_numpy()
            hidden = ref["tip_visible"].to_numpy() == 0
            for k in range(len(fr)):                    # hidden-tip bands (one frame wide each)
                if hidden[k]:
                    ax.axvspan(fr[k] - 0.5, fr[k] + 0.5, color=NEUTRAL, lw=0)
            for j, r in enumerate(runs):
                d = r.frames[r.frames["seq"] == s].sort_values("frame")
                x, y = broken(d["frame"].to_numpy(), np.minimum(d["tip_err_px"].to_numpy(float), clip))
                ax.plot(x, y, color=colors[r.name], lw=1.2)
                ft = d.loc[d["tip_false"] == 1, "frame"]
                ax.plot(ft, np.full(len(ft), clip * (1.08 + 0.08 * j)), "|", color=colors[r.name], ms=6, mew=1.2,
                        clip_on=False)
                ie = d.loc[d["identity_error"] == 1, "frame"]
                ax.plot(ie, np.full(len(ie), clip * 0.9), "x", color=colors[r.name], ms=5, mew=1.4)
            ax.set_ylim(0, clip)
            ax.set_xlim(fr.min() - 1, fr.max() + 1)
            ax.set_title(f"{s}  ({len(fr)} frames, tip hidden in {hidden.sum()})", loc="left", fontsize=8.5)
            ax.set_ylabel("tip err (px)")
        if len(runs) > 1:
            legend_for(fig, [(r.name, colors[r.name]) for r in runs])
        pdf.savefig(fig)
        plt.close(fig)


def pages_images(pdf, runs, max_images: int, per_page: int = 3):
    for r in runs:
        for cat, desc in (("identity_errors", "frames with an identity error"),
                          ("worst", "lowest per-frame score (Dice − px penalty)"),
                          ("random", "random frames")):
            files = sorted((r.qual_dir / cat).glob("*.png"))[:max_images] if r.qual_dir.exists() else []
            if not files:
                if cat == "identity_errors" and r.qual_dir.exists():
                    fig = new_page(f"{r.name} · identity errors", "none in this split")
                    pdf.savefig(fig)
                    plt.close(fig)
                continue
            for p0 in range(0, len(files), per_page):
                fig = new_page(f"{r.name} · {cat.replace('_', ' ')}", desc)
                for i, f in enumerate(files[p0:p0 + per_page]):
                    ax = fig.add_axes([0.04, 0.62 - i * 0.29, 0.92, 0.28])
                    ax.imshow(plt.imread(f))
                    ax.axis("off")
                pdf.savefig(fig)
                plt.close(fig)


class PngTee:
    """PdfPages stand-in that also writes each page to <png_dir>/page_NN.png."""

    def __init__(self, pdf, png_dir):
        self.pdf, self.dir, self.n = pdf, Path(png_dir) if png_dir else None, 0
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def savefig(self, fig):
        self.pdf.savefig(fig)
        self.n += 1
        if self.dir:
            fig.savefig(self.dir / f"page_{self.n:02d}.png", dpi=80)


# ---- main ----------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", default=[], metavar="NAME=DIR",
                   help="run directory (repeat to compare runs); default: output_dir of --config")
    p.add_argument("--config", default="configs/local/local.yaml", help="used only when no --run is given")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--splits-summary", default="splits/eligible/summary.json")
    p.add_argument("--max-images", type=int, default=6, help="qualitative figures per category and run")
    p.add_argument("--out", default=None, help="PDF path (default: <first run>/report_<split>.pdf)")
    p.add_argument("--png-dir", default=None, help="also save every page as a PNG here (e.g. for slides)")
    args = p.parse_args()

    specs = [s.split("=", 1) if "=" in s else (Path(s).name, s) for s in args.run]
    if not specs:
        out_dir = yaml.safe_load(Path(args.config).read_text())["output_dir"]
        specs = [(Path(out_dir).name, out_dir)]
    if len(specs) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} runs per report (colour slots); got {len(specs)}")
    runs = [Run(n, d, args.split) for n, d in specs]
    ss = Path(args.splits_summary)
    splits_summary = json.loads(ss.read_text()) if ss.exists() else None
    out = Path(args.out or runs[0].path / f"report_{args.split}.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(out) as real_pdf:
        pdf = PngTee(real_pdf, args.png_dir)
        page_overview(pdf, runs, args.split, splits_summary)
        page_headline(pdf, runs, args.split)
        page_curves(pdf, runs)
        page_by_visibility(pdf, runs)
        page_error_dist(pdf, runs)
        page_peaks(pdf, runs)
        page_per_sequence(pdf, runs)
        pages_timelines(pdf, runs)
        pages_images(pdf, runs, args.max_images)
        d = real_pdf.infodict()
        d["Title"] = f"Needle evaluation report ({args.split})"
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
