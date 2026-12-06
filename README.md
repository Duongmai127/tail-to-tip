# curved-needle-tracking

Curved suture-needle perception in endoscopic video. A U-Net (ResNet-34, 768 px) predicts:
- the needle mask;
- a heatmap per endpoint (tail, tip);
- optionally, the **visible needle shaft as ordered keypoints** (tail side → tip side, with breaks
  where the shaft is hidden).

The current study asks whether a network built to output the ordered shaft beats a mask + heatmap
network whose outputs are post-processed into the same keypoints, and how well each recovers the
medial-axis curvature. Design, losses, metrics and run steps:
[docs/ordered_shaft/README.md](docs/ordered_shaft/README.md).

## Layout

```
src/curved_needle_tracking/
  config.py        all settings (dataclass); YAML + --set overrides
  dataset.py       split JSON -> image, mask, heatmaps, false-end maps, ordered-shaft targets (albumentations)
  model.py         U-Net + tail/tip heatmaps (+ visibility head, shaft fields, polyline head)
  losses.py        Dice + BCE mask, focal heatmap, visibility BCE, false-end penalty, shaft-field and polyline terms
  polyline.py      ordered shaft: losses, shape priors, decoders (shaft fields; mask + heatmaps), shaft and
                   curvature metrics
  metrics.py       mask metrics (Dice, edge-tolerant Dice, clDice), keypoint PCK / F1, identity errors
  evaluation.py    one-pass evaluation, visibility decision + temporal smoothing, summaries
  skeleton.py      thinning, longest path, chaining, polyline resampling / clipping
  frame_ignore.py  configs/local/ignore_frames.yaml handling
scripts/
  train.py  evaluate.py                       training, evaluation (+ figures)
  launch_polyline.sh                          trains + evaluates the study arms over GPUs and seeds
  ../colab_train.py                           one arm x one seed on Colab (one cell; see the docs)
  baseline_nnunet.py  baseline_hrnet.py      external baselines (nnU-Net + post-processing; HRNet ordered points)
  ../colab_baselines.py                       either baseline on Colab (one cell)
  compare_polyline_val.py  compare_seeds_val.py   multi-seed comparisons with a two-level bootstrap
                                              (ordered shaft + curvature; tail / tip + mask)
  check_polyline_targets.py  bench_latency.py target overlays; inference latency per arm
  report_pdf.py  review_frames_pdf.py         run report PDF; label review PDF of one sequence
  check_kp_in_mask.py -> select_mask_pieces.py -> sample_centerline_points.py -> make_splits.py
      -> add_centerline_pieces.py             dataset construction (see below)
configs/
  example_polyline.yaml       base config of the study (every arm = this + overrides)
  example_train.yaml          the mask + heatmap model alone
  example_eval.yaml           evaluation / inference (heatmap peak > 0.3, 5-frame majority)
  example_splits.yaml         sequence-level val / test lists for make_splits.py
  example_ignore_frames.yaml  frame ranges left out of the dataset
  local/                      your copies with real paths (git-ignored)
docs/ordered_shaft/README.md  the ordered-shaft study
```

## Setup

```bash
uv sync            # Python >= 3.12, torch (CUDA 11.8 wheels), opencv-contrib, smp, albumentations 2
mkdir -p configs/local
cp configs/example_polyline.yaml configs/local/polyline768.yaml     # then edit paths / path_remap
```

`skeleton.py` needs `cv2.ximgproc` from opencv-contrib-python. If albumentations' opencv-python-headless
was installed after it, reinstall opencv-contrib-python last.

## Train and evaluate

```bash
uv run python scripts/train.py --config configs/local/polyline768.yaml --set output_dir=outputs/my_run
uv run python scripts/evaluate.py --config outputs/my_run/config.yaml --split val \
    --set presence_source=heatmap presence_thresh=0.3 visibility_smoothing=majority \
          val_json=splits/final_pieces/val.json
```

For the whole study (all arms, three seeds), use `scripts/launch_polyline.sh`; see the docs.

`evaluate.py` writes two folders:
- `<out>/<split>_eval/`: summary, per-frame metrics, figures;
- `<out>/<split>_sequences/`: per-frame table, per-sequence and temporal measures, threshold and
  smoothing sweeps.

Pixel metrics are in pixels of a `metric_ref_size` input (768 in the study configs). Ordered-shaft
columns:
- `poly_*`: the model's own ordered output;
- `post_*`: decoded from its mask + heatmaps, for every model.

For a causal (live) visibility decision use `--set visibility_smoothing=hysteresis`.

## Rebuilding the dataset

From the annotated recordings (`frames/`, `masks/`, `keypoints.json` per sequence):

```bash
python scripts/check_kp_in_mask.py --out outputs/kp_in_mask              # frames whose keypoints lie on the mask
python scripts/select_mask_pieces.py --out outputs/mask_pieces \
    --write-masks outputs/mask_pieces/masks                               # <= 3 pieces, eligible_frames.json
python scripts/sample_centerline_points.py --out outputs/centerline_points   # ordered centerline points
python scripts/make_splits.py --out splits/final --min-seq-frames 20     # sequence-level train / val / test
```

Then add the dense centerline pieces (`*_pieces` splits) as in step 1 of the docs.

Split JSONs store absolute paths. Set `path_remap` in the config when the data lives elsewhere.
