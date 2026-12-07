# Ordered visible-shaft keypoints

**Question.** Can a network built to output the **visible needle shaft as ordered keypoints** (tail
side → tip side, tip and tail included, breaks where the shaft is hidden) do better than a network
that outputs only a **mask and tail/tip heatmaps**, followed by post-processing into the same ordered
keypoints? We also measure how well each one recovers the **medial-axis curvature**.

Visible parts only: nothing is predicted where the shaft is hidden (no amodal completion).

Code:
- `model.py`: `ShaftFieldHead` and `PolylineHead`.
- `polyline.py`: losses, shape priors, the decoders, and the shaft and curvature metrics.
- `dataset.py`: `_polyline_targets`.
- `skeleton.py`: skeleton, chain and polyline helpers shared with the ground-truth pipeline.
- `evaluation.py`: `poly_*` / `post_*` columns.

Base config: `configs/example_polyline.yaml`. Launcher: `scripts/launch_polyline.sh`.

## Arms

Every arm is the same U-Net (ResNet-34, 768 px). All arms are trained on the same frames with the
same schedule and the same checkpoint rule (Dice + keypoint F1). Only the heads and the losses
differ.

| Arm | Heads on top of mask + heatmaps | Its own ordered output (`poly_*`) |
|---|---|---|
| **baseline** | none | none; its ordered shaft is the post-processing below (`post_*`) |
| **E1** | shaft fields (centerline heat + tail→tip tangent) | fields decoded by hand: skeleton → smooth (`field_smooth_px`, 2 like the GT pipeline; 0 before 2026-12-07) → chain → orient by the tangent |
| **E2** | shaft fields + polyline head | learned: K points, breaks, end types |
| **E4** | polyline head only | learned |
| **R1–R4** | E2 + a shape prior on the points | learned (R1 convexity, R2 relaxed ellipse, R3 strict ellipse, R4 R1 + R2) |

**Post-processing of mask + heatmaps (`post_*`, every arm).** `polyline.decode_mask_heatmaps`
applies the pipeline that built the ground-truth centerlines (`scripts/sample_centerline_points.py`)
to the model's **predicted** mask and tail/tip:

1. Fill holes, thin, and keep the longest skeleton path of each piece; smooth it.
2. Chain the pieces end to end.
3. Orient the chain from the predicted tail to the predicted tip (only keypoints predicted visible:
   heatmap peak > 0.3 in that frame).
4. Cut the chain at a keypoint that lies within 12 px and put the keypoint at the end.
5. Sample K points with both ends of every piece. End types: `endpoint` where a keypoint was
   snapped, `border` at the image edge, otherwise `occluded`.

This makes the baseline as strong as its outputs allow: it is the labelling procedure itself, run on
predictions.

The comparisons that answer the question (`scripts/compare_polyline_val.py`):

| Comparison | Asks |
|---|---|
| `E2:poly` (also `E1:poly`, `E4:poly`) vs `baseline:post` | Does a model that outputs the ordered shaft beat mask + heatmap + post-processing? |
| `E2:post` vs `baseline:post` | Do the extra heads improve the mask / heatmaps themselves? |
| `E2:poly` vs `E2:post` | Within one model: its learned output vs post-processing of its own mask |
| `R*:poly` vs `E2:poly` | Does a shape prior help? |

## Output per frame

| Output | Shape | Meaning |
|---|---|---|
| `points` | K x 2 (K = 16) | Ordered points, tail side first, in input px. **Both ends of every visible piece are points**; the rest are spread along each piece in proportion to its length |
| `breaks` | K - 1 logits | 1 = points k and k+1 lie on different pieces (a gap between them) |
| `ends` | 2 x 3 logits | Type of the first and the last point: `endpoint` (it is the tail / tip), `occluded` (the shaft goes behind tissue / grasper), `border` (cut by the image edge) |

- The tail/tip coordinates still come from the heatmaps. With `presence_source: polyline`, the
  evaluation decides tail/tip visibility from the end types instead of the heatmap peak. On seed 29
  this was worse than the heatmap peak.
- Index k is not a fixed physical spot on the needle. Points are spread over the **visible** length,
  so temporal metrics compare whole curves, not indices.
- **Break decoding** (`polyline.decode_breaks`):
  - A break fires where its logit > `poly_break_thresh` (0).
  - With `poly_break_merge: true`, a run of adjacent breaks keeps only its strongest one.
  - Ground-truth breaks are never adjacent, because every piece has ≥ 2 points. The head, trained
    with a positive weight of 5, tends to fire on both segments next to a gap. On seed 29, merging
    raised the share of frames with the correct break count from ~34 % to ~92 %.
  - `per_frame.csv` keeps the raw logits (`*_break_logits`).

## Architecture

```
image 768x768 ─► ResNet-34 encoder ─► U-Net decoder (16 ch, full res) ─┬─► mask head
                   │ stride 8 (128 ch)                                  ├─► tail / tip heatmaps
                   │ stride 16 (256 ch)                                 ├─► presence head (trained, not used at inference)
                   │                                                    ├─► ShaftFieldHead     3 ch, full res
                   │                                                    │     ch 0: centerline heat (visible pieces only)
                   │                                                    │     ch 1-2: tail->tip tangent
                   └──────────────────────────────────────────────────► PolylineHead
     PolylineHead:
       tokens  = 1x1 conv(stride-16 features) -> 128 ch, + 2D sine position code   (48 x 48 tokens)
       queries = 16 learned embeddings, one per position along the shaft
       3 x transformer decoder layer (self-attention among queries, cross-attention to tokens)
         -> initial points (sigmoid -> px), stage 0
       2 x refinement: sample a 3x3 grid (4 px apart) around each point from
             [decoder output, stride-8 features, detached field maps],
             update the query, move the point by tanh(.) * 8 px            -> stages 1, 2
       breaks = MLP(query_k, query_k+1)
       end types = MLP(5x5 grid around the first / last point, its query, the mean query)
```

- `forward(x)` returns `(mask, heatmap, presence)`.
- `forward(x, return_aux=True)` adds
  `aux = {"field": [B,3,H,W] or None, "poly": {"points": [stage0, stage1, stage2], "breaks", "ends"} or None}`.
- The field maps enter the polyline head **detached**, so the polyline loss does not reshape them.
- The query embeddings are ordinary parameters trained by the point / break / end losses. There is
  no separate embedding loss, and slot k is always compared with ground-truth point k.
- Each frame starts from the same queries; nothing is carried between frames.
- Latency: `scripts/bench_latency.py`. The reference is 30.4 ms for the baseline at 768 px, fp16,
  batch 1, on an A40.

## Loss

The baseline has 5 terms. E2 adds 6, for 11 in total. The prior arms add 1–2 more.

| # | Term | On | Weight | What it does |
|---|---|---|---|---|
| 1 | Dice | mask | 1 | Overlap of the needle mask |
| 2 | BCE | mask | 1 | Per-pixel needle vs background |
| 3 | Focal heatmap | tail/tip heatmaps | 1 | CenterNet loss, one peak per visible endpoint |
| 4 | Presence BCE | presence head | 1 | Is the tail / tip visible |
| 5 | False-end penalty | tail/tip heatmaps | 1 | No tail/tip peak at grasper cuts or tissue-entry ends |
| 6 | Field heat (focal) | centerline heat | 1.0 | Where the visible medial axis is |
| 7 | Field tangent (1 - cos) | tangent | 0.5 | Which way the tip is (shaft pixels of frames with known order) |
| 8 | Points (Huber, px) | ordered points | 0.05 / px | Point k near ground-truth point k: order and spacing; averaged over the 3 stages |
| 9 | Curve (Huber, px) | ordered points | 0.05 / px | Two-way distance between the polylines: shape, not sliding along it |
| 10 | Breaks (BCE, positive weight 5) | break logits | 0.5 | Where the gaps are |
| 11 | End types (CE) | end logits | 0.5 | Tail/tip, occluded end, or image border |
| 12 | Shape prior (ablation) | final points | ramp x weight | see below |

- **Frames with no labelled tail or tip** (~1 %): terms 8–11 use whichever ground-truth order
  (forward or reversed) fits the prediction better. The tangent term is off on these frames.
- **Units:** losses are in px at `img_size`. Check `train.log` at epochs 0–1, and rescale terms 8 and
  9 if they dominate.

### Shape priors (term 12)

The priors act on the final points. They start at epoch 10 and ramp up over 5 epochs.

| Arm | `poly_reg` | Definition | Active on |
|---|---|---|---|
| R1 | `convex` | A projected circular arc has no inflection: hinge on turns whose sign disagrees with the majority (turns < 2 deg ignored) | frames whose ground-truth points are convex |
| R2 | `ellipse` | Relaxed ellipse: Sampson distance d to the ellipse fitted to all points; Huber(max(0, d - tau)), tau = max(1 px, ground-truth residual + 0.5 px) | ground-truth fit residual ≤ 2 px and (turn ≥ 20 deg or ≥ 2 pieces spanning ≥ 60 px) |
| R3 | `ellipse_strict` | Huber(d), no deadband | every frame with ≥ 5 deg of turning |
| R4 | `convex_ellipse` | R1 + R2 | |

The training log counts the frames each prior acted on (`reg_convex_n`, `reg_ellipse_n`).

## Metrics (px of the 768-px input)

These metrics are computed for each source (`poly_*` = the model's own output, `post_*` = the mask +
heatmap decode) on frames with a visible needle.

| Metric | Meaning |
|---|---|
| `curve_prec@t`, `curve_rec@t`, `curve_f1@t` (t = 5, 10 px) | Share of the predicted polyline within t of the ground truth, and of the ground truth within t of the prediction. Also reported by number of pieces |
| `chamfer_px`, `fp_len_px` | Mean two-way distance; predicted length farther than 10 px from the ground truth |
| `order_flip_rate` | Frames with known order where the first and last points are swapped |
| `end0_err_med`, `endK_err_med` | Distance of the first and last points to the ground truth |
| `break_precision / recall / f1` | Predicted gaps matched to true gaps (midpoints within 20 px) |
| `end0_type_acc`, `endK_type_acc` | End-type accuracy (not for E1: no end types) |
| **`curv_mae_per_kpx`** | **Medial-axis curvature**: at every interior predicted vertex within 10 px of the ground-truth shaft, \|κ(p_i-1, p_i, p_i+1) − κ_GT\|, where κ_GT is the Menger curvature of the ground-truth piece at the projection with the same arc lengths to either side (scale-matched). In 1/1000 px; a circle of radius 200 px has κ = 5 |
| **`turn_err_deg`** | Total turning of the visible shaft (sum over pieces of \|sum of turning angles\|), predicted vs ground-truth points (same K sampling): \|difference\| in degrees |
| **`wiggle_deg`** (`wiggle_gt_deg`) | Excess turning: sum of \|turning angles\| − total turning. 0 for a curve that bends one way. Zig-zag and inflections add to it. The ground-truth value is the noise floor of the labels |
| `reversals_per_100_pairs` (temporal) | Consecutive frames where the first → last chord turns by > 90 deg while the ground-truth chord does not |

Tail/tip and mask metrics are as before: Dice, F1 within (9, 6) px, false / missed rates, identity
errors, final rule (heatmap peak > 0.3, majority over 5 frames).

## Seed-29 screening (val; before break merging and post-processing existed)

- E1 (hand-decoded fields) beat E2 on curve F1@5 (0.964 vs 0.932), break F1 (0.93 vs 0.63),
  off-shaft length (0.9 vs 6.1 px) and order flips (0.8 vs 1.4 %). The gap was mostly on 3 hard
  videos.
- No shape prior helped; R4 lowered Dice and curve F1.
- Dice stayed within 0.004 of the baseline for every arm except R4.
- The baseline was not scored on the ordered shaft then. `post_*` is new and makes that comparison
  possible.

These numbers used the unmerged break decoding. Re-evaluate the checkpoints (step 6 below) before
comparing them with new runs.

## How to run (GPU machine)

Run all commands from the repo root. The split JSONs hold absolute paths and are git-ignored.

**Step 0: code and environment.**

```bash
git clone <repo> && cd <repo> && git checkout ordered-shaft
uv sync
uv run python -c "import cv2; assert hasattr(cv2.ximgproc, 'thinning')"    # opencv-contrib must win over opencv-headless
```

**Step 1: data.** The training machine needs three things:
- the frames (`<data>/<video>/frames/*.jpg`);
- the filtered masks (`outputs/mask_pieces/masks` of the dataset build);
- the split JSONs with dense centerline pieces: `splits/eligible_pieces` (train/val) and
  `splits/final_pieces` (val/test), 43 MB each.

To build the splits on the machine that has the raw data, run the dataset steps of the main
README, then:

```bash
uv run python scripts/sample_centerline_points.py --out outputs/centerline_pieces --piece-step 4 \
    --no-update-ignore --n-overlays 0 --workers 32 --ignore-config configs/local/ignore_frames.yaml
uv run python scripts/add_centerline_pieces.py --centerlines outputs/centerline_pieces/centerline_points.json \
    --splits-dir splits/eligible --out splits/eligible_pieces
uv run python scripts/add_centerline_pieces.py --centerlines outputs/centerline_pieces/centerline_points.json \
    --splits-dir splits/final --out splits/final_pieces
tar czf needle_splits_pieces.tgz splits/eligible_pieces splits/final_pieces      # copy to the GPU machine
```

**Step 2: config.**

```bash
mkdir -p configs/local outputs/polyline
cp configs/example_polyline.yaml configs/local/polyline768.yaml
```

Point the JSON paths at the new machine with `path_remap` in `configs/local/polyline768.yaml`. Use
absolute paths; `$HOME` is not expanded:

```yaml
path_remap:
  "/cranberry-2/ARPA-H/Vanderbilt/Suturing Task 3.7/Annotated Suturing Perception Training Data/Data for Training": "/home/ubuntu/needle/data"
  "/home/maix1/curved-needle-tracking/outputs/mask_pieces/masks": "/home/ubuntu/needle/masks_filtered"
```

**Step 3: check the targets (CPU, ~1 min).** This also proves the paths resolve. In the images:
- white = ground-truth pieces;
- red → blue dots = ordered points;
- yellow crosses = breaks.

```bash
uv run python scripts/check_polyline_targets.py --config configs/local/polyline768.yaml --split val --n 24
```

**Step 4: smoke test (one GPU, ~5 min).** Not a result; it checks memory and the code paths.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train.py --config configs/local/polyline768.yaml --set \
    output_dir=outputs/polyline/smoke epochs=2 frame_stride=50 freeze_encoder_epochs=1 \
    poly_reg=convex_ellipse poly_reg_start_epoch=1 poly_reg_ramp_epochs=1
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --config outputs/polyline/smoke/config.yaml --split val \
    --set val_json=splits/final_pieces/val.json --out outputs/polyline/smoke
nvidia-smi        # during the smoke run: memory per run decides PER_GPU
CUDA_VISIBLE_DEVICES=0 uv run python scripts/bench_latency.py --config configs/local/polyline768.yaml
```

**Step 5: train and evaluate the arms.** Each run takes ~1.6 h on an A40. `nohup` keeps the
launcher running after the ssh session closes.

```bash
DRY_RUN=1 GPUS="0 1" ARMS="baseline E1 E2 E4" SEEDS="29 42 127" bash scripts/launch_polyline.sh
nohup env GPUS="0 1" PER_GPU=1 ARMS="baseline E1 E2 E4" SEEDS="29 42 127" \
    bash scripts/launch_polyline.sh > outputs/polyline/launch_main.out 2>&1 &
tail -f outputs/polyline/launcher.log
# shape-prior ablation (one seed is enough to screen; add seeds for any arm that looks better than E2)
nohup env GPUS="0 1" ARMS="R1 R2 R3 R4" SEEDS=29 \
    bash scripts/launch_polyline.sh > outputs/polyline/launch_priors.out 2>&1 &
```

Results go to `outputs/polyline/<arm>_s<seed>/`: `history.csv`, `train.log`, `best_model.pt`,
`val_eval/`, `val_sequences/per_frame.csv`.

**Step 6: re-evaluate after a change to evaluation code** (no training; also works without a GPU).

```bash
EVAL_ONLY=1 GPUS="0" ARMS="baseline E1 E2 E4" SEEDS="29 42 127" bash scripts/launch_polyline.sh
EVAL_ONLY=1 GPUS=cpu JOBS_CPU=2 ARMS="E2" SEEDS=29 bash scripts/launch_polyline.sh
```

**Step 7: compare (CPU).**

```bash
# ordered shaft + curvature: every entry vs mask + heatmap post-processing of the baseline
uv run python scripts/compare_polyline_val.py --root outputs/polyline \
    --runs baseline:post E1:poly E2:poly E4:poly E2:post E1:post R1:poly R2:poly R3:poly R4:poly --ref baseline:post
# tail / tip and mask metrics vs the baseline
uv run python scripts/compare_seeds_val.py --root outputs/polyline --runs baseline E1 E2 E4
```

**Step 8: test, once, with the chosen arm and the baseline.**

```bash
for r in baseline_s29 E2_s29; do
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --config outputs/polyline/$r/config.yaml --split test \
      --set presence_source=heatmap presence_thresh=0.3 visibility_smoothing=majority majority_window=5 \
      test_json=splits/final_pieces/test.json --out outputs/polyline/$r
done
```

**Colab: one arm × one seed.** [colab_train.py](../../colab_train.py) is a single Colab cell that clones
this branch, installs the pinned packages, unpacks the three Drive tars (`needle_data.tar`,
`needle_masks.tar`, `needle_splits_pieces.tar`), then runs `scripts/train.py` and `scripts/evaluate.py`
with this base config and the launcher's arm overrides and evaluation settings. Set `arm` and `seed`
in its `CFG`. Results go to `MyDrive/needle_runs/polyline/<arm>_s<seed>/` in the launcher's layout, so
step 7 works on them after `rclone copy eric-gdrive:needle_runs/polyline outputs/polyline`.
- **GPU:** E2 needs about 18 GB at batch 16, so use an L4 or A100 runtime.
- **Frame cache:** the training frames are resized to 768 px once and stored as BMP on the local disk
  (about 10 GB). It gives the same pixels and labels as resizing on the fly; the scaled points
  differ by float rounding (< 1e-4 px).
- **Code:** taken from `needle_code.tar` in the Drive dataset folder when it exists, else cloned from
  GitHub, which for a private repo needs a token in the Colab secret `GH_TOKEN`. Refresh the tar after each
  commit with the `git archive` command at the top of the script.
- **Disconnects:** `train.py` cannot resume, so an interrupted run restarts from scratch.

## External baselines

Both are trained on the same frames (768 px, `splits/eligible_pieces`, every 2nd frame) and scored
by the same evaluation (`scripts/evaluate.py`, val of `splits/final_pieces`). Run either from one
Colab cell, [colab_baselines.py](../../colab_baselines.py) (`approach = "nnunet"` or `"hrnet"`).
Results go to `needle_runs/polyline/<approach>_s<seed>/`, next to the arms.

| Entry | What | Question |
|---|---|---|
| `nnunet:post` | nnU-Net 2D ([scripts/baseline_nnunet.py](../../scripts/baseline_nnunet.py)) with 4 classes: background, needle, tail disk, tip disk (radius 9 / 6 px). Its probabilities stand in for the mask (1 - P(background)) and the tail / tip heatmaps, then the usual post-processing | Is mask + post-processing only weak because our U-Net is? |
| `hrnet:poly` | HRNet-W32 ([scripts/baseline_hrnet.py](../../scripts/baseline_hrnet.py)): the 16 ordered points as 16 heatmaps (stride 4), as in human-pose estimation. A break goes where consecutive points are > 3× the median spacing apart; no end types | Does a standard fixed-keypoint model do the ordered shaft as well? |

- **Training budget:** nnU-Net uses `nnUNetTrainer_100epochs` (100 × 250 iterations, its own
  augmentation, checkpoint with the best validation Dice). HRNet uses 40 epochs and the repo's
  augmentation, keeping the checkpoint with the lowest validation point error.
- **What each one is scored on:** HRNet has no mask or tail / tip output, so only its `poly_*`
  columns mean anything.
- **Compare:**

```bash
uv run python scripts/compare_polyline_val.py --root outputs/polyline \
    --runs baseline:post E1:poly E2:poly nnunet:post hrnet:poly --ref baseline:post
```

- **Test split** ([scripts/run_baseline_test.sh](../../scripts/run_baseline_test.sh)): evaluates trained
  checkpoints (HRNet, nnU-Net and the arms) on `splits/final_pieces/test.json` with the val settings and
  writes `<run>_s<seed>/test_eval/` and `test_sequences/`. Compare with `compare_polyline_val.py --split test`.

## Decision rules (fixed before the runs)

- **A dedicated architecture is better** if `E2:poly` (or `E1:poly` / `E4:poly`) beats
  `baseline:post` on `curve_f1@5` with the 95 % CI excluding 0 (3 seeds, two-level bootstrap), and
  is not worse on `curv_mae_per_kpx` / `turn_err_deg` beyond the CI. It must also not be worse than
  the baseline on tail/tip F1 or Dice beyond the CI (seed noise in tip F1 is ~0.01).
- **The heads help the mask/heatmaps** if `E2:post` beats `baseline:post` the same way.
- **The learned head beats hand decoding** if `E2:poly` beats `E1:poly`. Otherwise E1 is the
  simpler method.
- **A shape prior is adopted** only if it improves `curve_f1@5_multi`, `curv_mae_per_kpx`,
  `wiggle_deg` or the flips/reversals with the CI excluding 0. Otherwise it is reported as a negative
  result.

## Limits

- The ground-truth shaft comes from the mask skeleton, so no method can be more accurate than the
  mask labels. Mask labels may include thread past the tail.
- Curvature is measured on the K = 16 output points, the representation every method shares. A
  long shaft has ~20–25 px between points, so very local curvature is not resolved.
- The post-processing uses a single-frame visibility rule (peak > 0.3) to anchor the tail/tip; the
  tail/tip metrics use the 5-frame majority vote.
