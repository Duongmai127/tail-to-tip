#!/usr/bin/env bash
# Ablation on K, the number of ordered points the shaft is sampled with (poly_points, 16 in every other run).
# It trains nothing: K only enters at decoding (decode_fields / decode_mask_heatmaps sample K points with both
# ends of every visible piece) and in the K-point GT the shape metrics compare against, so the trained
# checkpoints are re-evaluated with poly_points=K. The keypoint regressors (HRNet-W32, MID-POSE) predict a
# fixed K = 16 and would need retraining, so they are not part of this ablation.
#
#   ARM E1        ROOT/E1_s<SEED>/best_model.pt        -> field decoding (poly_) and the mask route (post_)
#   ARM baseline  ROOT/baseline_s<SEED>/best_model.pt  -> the mask baseline (post_)
#
# Usage (from the repo root):
#   SMOKE=1 bash scripts/run_k_ablation.sh                       # one K, one seed, first 48 test frames
#   nohup bash scripts/run_k_ablation.sh > outputs/k_ablation/run.out 2>&1 &
#   uv run python scripts/k_ablation_summary.py                  # table + figure from the results
#
# Results: OUT/<arm>_s<seed>/K<k>/{test_eval,test_sequences,test_eval.log}. A job whose
# test_sequences/per_frame.csv exists is skipped, so an interrupted run resumes.
#
# Options (environment variables):
#   KS     default "4 8 12 16 24 32 48 64" (K >= 4; at most K/2 visible pieces are kept, as in training)
#   SEEDS  default "29 42 127"      ARMS  default "E1 baseline"
#   GPUS   default "0 1 2": one worker per GPU, jobs dealt round-robin, each worker runs its jobs in turn
#   BASE   default configs/local/polyline768.yaml     ROOT  default outputs/polyline (the trained runs)
#   OUT    default outputs/k_ablation                 SPLIT default test (test | val)
#   WORKERS data-loader workers per job, default min(nproc / #GPUs, 8)
#   SMOKE  1 = K=8, seed 29, first 48 frames, into OUT/smoke/
set -euo pipefail

KS=${KS:-"4 8 12 16 24 32 48 64"}
SEEDS=${SEEDS:-"29 42 127"}
ARMS=${ARMS:-"E1 baseline"}
GPUS=${GPUS:-"0 1 2"}
BASE=${BASE:-configs/local/polyline768.yaml}
ROOT=${ROOT:-outputs/polyline}
OUT=${OUT:-outputs/k_ablation}
SPLIT=${SPLIT:-test}
SMOKE=${SMOKE:-0}
read -ra GPU_LIST <<< "$GPUS"
WORKERS=${WORKERS:-$(( $(nproc) / ${#GPU_LIST[@]} > 8 ? 8 : $(nproc) / ${#GPU_LIST[@]} ))}
VAL_JSON=splits/final_pieces/val.json
TEST_JSON=splits/final_pieces/test.json
JSON=$([[ $SPLIT == val ]] && echo "$VAL_JSON" || echo "$TEST_JSON")
[[ -f "$BASE" && -f "$JSON" ]] || { echo "missing $BASE or $JSON"; exit 1; }
log() { echo "$(date '+%F %T') $*"; }

if [[ $SMOKE == 1 ]]; then
  KS=8; SEEDS=29; OUT=$OUT/smoke
  mkdir -p "$OUT"
  uv run --no-sync python - "$JSON" "$OUT/$SPLIT.json" <<'EOF'
import json, sys
json.dump(json.load(open(sys.argv[1]))[:48], open(sys.argv[2], "w"))
EOF
  JSON=$OUT/$SPLIT.json
fi
mkdir -p "$OUT"

# the evaluation settings of run_baseline_test.sh (the paper's test numbers); the evaluated split reads $JSON
if [[ $SPLIT == test ]]; then SPLITS=(val_json="$VAL_JSON" test_json="$JSON"); else SPLITS=(val_json="$JSON" test_json="$TEST_JSON"); fi
EVAL_SET=(presence_source=heatmap presence_thresh=0.3 visibility_smoothing=majority majority_window=5
          metric_ref_size=768 "kp_tol_px=[9.0,6.0]" id_near_px=22.5 "${SPLITS[@]}" num_workers="$WORKERS")

switches() {   # the arm's head switches (as in run_baseline_test.sh)
  case $1 in
    baseline) echo "shaft_fields=false polyline_head=false" ;;
    E1)       echo "polyline_head=false" ;;
    *) echo "unknown arm $1 (E1, baseline)" >&2; return 1 ;;
  esac
}

# all jobs: arm seed K
jobs=()
for arm in $ARMS; do
  switches "$arm" > /dev/null
  for seed in $SEEDS; do
    ckpt=$ROOT/${arm}_s$seed/best_model.pt
    [[ -f "$ckpt" ]] || { log "missing $ckpt"; exit 1; }
    for k in $KS; do
      (( k >= 4 )) || { log "K must be >= 4 (got $k)"; exit 1; }
      jobs+=("$arm $seed $k")
    done
  done
done
log "$SPLIT split $JSON: ${#jobs[@]} jobs (arms: $ARMS; seeds: $SEEDS; K: $KS) on GPUs ${GPU_LIST[*]}"

run_job() {   # arm seed K gpu
  local arm=$1 seed=$2 k=$3 gpu=$4 sw out
  read -ra sw <<< "$(switches "$arm")"
  out=$OUT/${arm}_s$seed/K$k
  if [[ -f $out/${SPLIT}_sequences/per_frame.csv ]]; then
    log "skip $arm s$seed K=$k (done)"; return 0
  fi
  mkdir -p "$out"
  log "GPU $gpu: $arm s$seed K=$k -> $out"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 uv run --no-sync python scripts/evaluate.py --config "$BASE" \
      --checkpoint "$ROOT/${arm}_s$seed/best_model.pt" --split "$SPLIT" --no-figures --out "$out" \
      --set "${sw[@]}" poly_points="$k" "${EVAL_SET[@]}" > "$out/${SPLIT}_eval.log" 2>&1 \
    || { log "FAILED $arm s$seed K=$k (see $out/${SPLIT}_eval.log)"; return 1; }
}

worker() {   # worker index: runs every #GPUs-th job on its GPU
  local w=$1 gpu=${GPU_LIST[$1]} failed=0
  for (( j = w; j < ${#jobs[@]}; j += ${#GPU_LIST[@]} )); do
    read -r arm seed k <<< "${jobs[$j]}"
    run_job "$arm" "$seed" "$k" "$gpu" || failed=1
  done
  return $failed
}

pids=()
for w in "${!GPU_LIST[@]}"; do
  worker "$w" &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
[[ $status == 0 ]] && log "all done -> $OUT" || { log "some jobs failed"; exit 1; }
