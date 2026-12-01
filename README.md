# curved-needle-tracking

Curved suture-needle segmentation with tail / tip keypoints for endoscopic video: a U-Net
(ResNet-34) predicts the needle mask and a heatmap per endpoint; visibility is decided from the
heatmap peak and smoothed over time.

## Layout

```
src/curved_needle_tracking/
  config.py        all settings (dataclass); YAML + --set overrides
  dataset.py       split JSON -> images, masks, heatmaps, false-end maps (albumentations)
  model.py         U-Net + tail/tip heatmap head (+ optional visibility head)
  model_necks.py   model_arch: unet_necks: wider last decoder stage, region neck (mask, DINO prior) and
                   endpoint neck (heatmaps, gets the detached mask), visibility head at the heatmap peaks
  losses.py        Dice+BCE mask, focal heatmap loss, visibility BCE, false-end penalty
  metrics.py       mask metrics (Dice, edge-tolerant Dice, clDice), keypoint PCK / F1, flips
  evaluation.py    one-pass evaluation, visibility decision + temporal smoothing, summaries
  skeleton.py      thinning / longest path / chaining (centerline labels)
  frame_ignore.py  configs/local/ignore_frames.yaml handling
  ellipse_regularizer.py   optional ellipse prior (off in the current configs)
  dino_teacher.py  DINOv3 foreground teacher: prototype bank, S_needle maps
  dino_viz/        DINO patch-feature analysis (python -m curved_needle_tracking.dino_viz)
scripts/
  train.py  evaluate.py  eval_sequences.py      training and evaluation
  dino_teacher.py                               DINOv3 teacher bank + S_needle maps
  compare_summaries.py  sweep_endpoint_gate.py  run comparison table, offline endpoint-gate sweep
  report_pdf.py  review_frames_pdf.py           comparison report, frame review PDFs
  check_kp_in_mask.py -> select_mask_pieces.py -> sample_centerline_points.py -> make_splits.py
                                                dataset construction (see below)
configs/
  example_train.yaml          training setup of the final model (768 px, focal + false-end losses)
  example_eval.yaml           evaluation / inference setup (heatmap peak > 0.3, 5-frame majority)
  example_splits.yaml         sequence-level val / test lists for make_splits.py
  example_ignore_frames.yaml  frame ranges left out of the dataset
  example_dino_prior.yaml     training setup with the DINOv3 foreground prior (= example_train + prior)
  example_necks.yaml          training setup of the decoder-necks model (= example_train + necks)
  example_dino_viz.yaml       DINO feature analysis
  local/                      your own copies with real paths and sequence names (git-ignored)
splits/final/               train / val / test JSONs used now
splits/eligible/            same frames plus 8 sequences with < 20 frames (the final model was trained on it)
```

## Setup

```bash
uv sync            # Python >= 3.12, torch (CUDA 11.8 wheels), opencv-contrib, smp, albumentations 2
mkdir -p configs/local
cp configs/example_train.yaml configs/local/train.yaml          # then edit paths
cp configs/example_eval.yaml configs/local/eval.yaml
cp configs/example_splits.yaml configs/local/splits.yaml        # only to rebuild the dataset
cp configs/example_ignore_frames.yaml configs/local/ignore_frames.yaml
```

## Train and evaluate

```bash
python scripts/train.py --config configs/local/train.yaml
python scripts/evaluate.py --config configs/local/eval.yaml --split val      # or --split test
python scripts/report_pdf.py --split val --run mine=outputs/my_run_eval --out outputs/report.pdf
```

`evaluate.py` writes `<output_dir>/<split>_eval/` (summary, per-frame metrics, figures) and
`<output_dir>/<split>_sequences/` (per-frame table, per-sequence and temporal measures,
threshold and smoothing sweeps). Pixel metrics are in pixels of a 512-px input. For a causal
(live) visibility decision use `--set visibility_smoothing=hysteresis`.

## DINOv3 foreground prior (experimental)

A DINOv3 ViT-L/16 teacher (block 18, 896-px input) scores every 16x16 patch with
`S_needle = sigmoid((max cos to needle prototypes - max cos to background prototypes) / tau)`.
Prototypes come from training videos only: needle patches with >= 25 % mask coverage that the
mask skeleton crosses, background k-means clusters, and optionally hard negatives
(background the first bank calls needle: thread, stent struts, jaw edges; `--k-hard`).
The U-Net gets a prior head distilled from S_needle (`dino_prior_head`, `dino_distill_weight`), so
inference needs no DINO. Evaluation can gate the predicted mask by the student or teacher prior
(`mask_gate`) and accept a tail / tip only near a skeleton endpoint of the mask (`endpoint_gate_px`).
The distillation target is `max(S_needle, GT mask)`, with extra weight where the teacher is confident
background on GT background (`dino_distill_neg_*`). `presence_head_type: local` makes the visibility
head look at the predicted endpoint itself (features sampled on a grid around each heatmap peak).

```bash
T=outputs/dino_teacher_L18_hn
CUDA_VISIBLE_DEVICES=0 python scripts/dino_teacher.py bank --teacher-dir $T --bank-json splits/eligible/train.json --layers 18 --k-hard 16
CUDA_VISIBLE_DEVICES=0 python scripts/dino_teacher.py maps --teacher-dir $T \
    --json splits/eligible/train.json splits/eligible/val.json splits/final/test.json --shard 0 2 &
CUDA_VISIBLE_DEVICES=1 python scripts/dino_teacher.py maps --teacher-dir $T \
    --json splits/eligible/train.json splits/eligible/val.json splits/final/test.json --shard 1 2; wait
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/local/dino_prior.yaml
```

## Rebuilding the dataset

From the annotated recordings (`frames/`, `masks/`, `keypoints.json` per sequence):

```bash
python scripts/check_kp_in_mask.py --out outputs/kp_in_mask              # frames whose keypoints lie on the mask
python scripts/select_mask_pieces.py --out outputs/mask_pieces \
    --write-masks outputs/mask_pieces/masks                               # <= 3 pieces, eligible_frames.json
python scripts/sample_centerline_points.py --out outputs/centerline_points   # ordered centerline points
python scripts/make_splits.py --out splits/final --min-seq-frames 20     # sequence-level train / val / test
```

Split JSONs store absolute paths; set `path_remap` in the config when the data lives elsewhere.
