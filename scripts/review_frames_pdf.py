"""
PDF for reviewing the labels of selected frames of one sequence, from a run's evaluation
(<run>/<split>_sequences/per_frame.csv of evaluate.py) and the split JSON (frame / mask paths, GT keypoints).

    # tips labelled visible that the model calls hidden (e.g. "tip on the tissue surface")
    python scripts/review_frames_pdf.py --run outputs/step1_long768 --seq ch_chicken_2 \
        --select missed_tip --out outputs/review/ch_chicken_2_missed_tip.pdf

--select
    missed_tip    tip visible in GT, predicted not visible
    false_tip     tip hidden in GT, predicted visible
    tip_visible   every frame with the tip visible in GT
    all           every frame of the sequence in the split

Page 1: the sequence over time: tip visibility-head probability and heatmap peak, grey bands
where the GT tip is hidden, ticks at the selected frames. Then 4 frames per page, each as a
context view and a close-up around the tip: green = GT mask outline, cyan ring = GT tip,
yellow ring = GT tail, cyan x = predicted tip position (argmax, drawn even when the frame is
predicted "not visible").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.backends.backend_pdf import PdfPages

SERIES = ["#2a78d6", "#eb6834"]                  # report palette: visibility head, heatmap peak
TEXT, TEXT2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d3"
TIP, TAIL, MASK = (0, 255, 255), (255, 255, 0), (0, 220, 0)   # RGB: cyan, yellow, green
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.edgecolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False})


def select(df: pd.DataFrame, how: str) -> pd.DataFrame:
    vis, pres = df["tip_visible"] == 1, df["tip_present"] == 1
    return {"missed_tip": df[vis & ~pres], "false_tip": df[~vis & pres],
            "tip_visible": df[vis], "all": df}[how]


def crop(img, cx, cy, half):
    H, W = img.shape[:2]
    x0, y0 = int(np.clip(cx - half, 0, max(W - 2 * half, 0))), int(np.clip(cy - half, 0, max(H - 2 * half, 0)))
    return img[y0:y0 + 2 * half, x0:x0 + 2 * half], x0, y0


def draw_frame(ann, row, ref_size):
    """-> (context RGB, close-up RGB) with GT and prediction drawn."""
    img = cv2.cvtColor(cv2.imread(ann["frame_path"]), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    m = cv2.imread(ann["mask_path"], cv2.IMREAD_GRAYSCALE) > 0
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, MASK, 1)
    tip = ann.get("tip_coords") if not ann.get("tip_occluded", True) else None
    tail = ann.get("tail_coords") if not ann.get("tail_occluded", True) else None
    # predicted tip: per_frame.csv stores it in px of a ref_size x ref_size input
    px, py = row["tip_pred_x"] * W / ref_size, row["tip_pred_y"] * H / ref_size
    centre = tip if tip is not None else (px, py)
    out = []
    for half, r in ((260, 14), (70, 6)):                      # context, close-up
        view = img.copy()
        for xy, col in ((tail, TAIL), (tip, TIP)):
            if xy is not None:
                cv2.circle(view, (int(round(xy[0])), int(round(xy[1]))), r, col, 2 if half > 100 else 1, cv2.LINE_AA)
        cv2.drawMarker(view, (int(round(px)), int(round(py))), TIP, cv2.MARKER_TILTED_CROSS, 2 * r, 1, cv2.LINE_AA)
        c, _, _ = crop(view, centre[0], centre[1], half)
        out.append(cv2.resize(c, (360, 360), interpolation=cv2.INTER_CUBIC if half < 100 else cv2.INTER_AREA))
    return out


def page_timeline(pdf, df, sel, title):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.95, title, fontsize=14, fontweight="bold", color=TEXT)
    fig.text(0.04, 0.92, f"{len(sel)} selected of {len(df)} frames in the split · grey: tip hidden in GT · "
             "ticks: selected frames · gaps: frames not in the split", fontsize=9, color=TEXT2)
    ax = fig.add_axes([0.07, 0.45, 0.9, 0.4])
    f = df["frame"].to_numpy()
    for x, hid in zip(f, df["tip_visible"].to_numpy() == 0):
        if hid:
            ax.axvspan(x - 0.5, x + 0.5, color=NEUTRAL, lw=0)
    brk = lambda y: np.where(np.r_[False, np.diff(f) != 1], np.nan, y)
    if df["tip_presence_prob"].notna().any():
        ax.plot(f, brk(df["tip_presence_prob"].to_numpy()), color=SERIES[0], lw=1.4, label="visibility head (tip)")
    ax.plot(f, brk(df["tip_peak"].to_numpy()), color=SERIES[1], lw=1.4, label="heatmap peak (tip)")
    ax.plot(sel["frame"], np.full(len(sel), 1.06), "|", color=TEXT, ms=8, clip_on=False)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("frame")
    ax.set_ylabel("probability / peak")
    ax.legend(loc="lower left", ncol=2)
    ax2 = fig.add_axes([0.07, 0.07, 0.9, 0.28])
    ax2.axis("off")
    lines = [f"frames: {', '.join(str(int(x)) for x in sel['frame'])}"]
    ax2.text(0, 1, "\n".join(lines), va="top", fontsize=8, color=TEXT2, wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run dir with <split>_sequences/per_frame.csv")
    p.add_argument("--seq", required=True, help="sequence name (suffix match, e.g. ch_chicken_2)")
    p.add_argument("--split", default="val")
    p.add_argument("--split-json", default=None, help="default: splits/eligible/<split>.json")
    p.add_argument("--select", default="missed_tip", choices=["missed_tip", "false_tip", "tip_visible", "all"])
    p.add_argument("--per-page", type=int, default=4)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    run = Path(args.run)
    df = pd.read_csv(run / f"{args.split}_sequences" / "per_frame.csv")
    df = df[df["seq"].str.endswith(args.seq)].sort_values("frame").reset_index(drop=True)
    if df.empty:
        raise SystemExit(f"no frames of a sequence ending in {args.seq!r} in {run}")
    seq = df["seq"].iloc[0]
    cfg_path = run / f"{args.split}_sequences" / "eval_config.yaml"
    ref = (yaml.safe_load(cfg_path.read_text()) or {}).get("metric_ref_size", 512) if cfg_path.exists() else 512
    anns = {(r["video_name"], int(r["frame_id"])): r
            for r in json.loads(Path(args.split_json or f"splits/eligible/{args.split}.json").read_text())}
    sel = select(df, args.select)
    out = Path(args.out or f"outputs/review/{seq.split('/')[-1]}_{args.select}.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(out) as pdf:
        page_timeline(pdf, df, sel, f"{seq} · {args.select.replace('_', ' ')} · run {run.name}")
        rows = list(sel.itertuples(index=False))
        for p0 in range(0, len(rows), args.per_page):
            chunk = rows[p0:p0 + args.per_page]
            fig, axes = plt.subplots(len(chunk), 2, figsize=(8.27, 11.69), squeeze=False)
            fig.subplots_adjust(left=0.03, right=0.97, top=0.95, bottom=0.02, hspace=0.25, wspace=0.04)
            fig.suptitle(f"{seq} · {args.select.replace('_', ' ')} · {p0 + 1}-{p0 + len(chunk)} of {len(rows)}",
                         fontsize=10, color=TEXT)
            for i, r in enumerate(chunk):
                r = r._asdict()
                ctx, zoom = draw_frame(anns[(seq, int(r["frame"]))], r, ref)
                prob = "–" if np.isnan(r["tip_presence_prob"]) else f"{r['tip_presence_prob']:.3f}"
                for ax, im, label in ((axes[i, 0], ctx, "context"), (axes[i, 1], zoom, "close-up")):
                    ax.imshow(im)
                    ax.axis("off")
                    ax.set_title(f"frame {int(r['frame'])} · {label} · head p(tip visible) = {prob} · "
                                 f"heatmap peak = {r['tip_peak']:.2f}" if label == "context" else label,
                                 fontsize=7.5, loc="left", color=TEXT)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"wrote {out}: {len(sel)} frames ({args.select}) of {seq}")


if __name__ == "__main__":
    main()
