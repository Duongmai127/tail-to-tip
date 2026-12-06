#!/usr/bin/env bash
# Ordered visible shaft: training + val evaluation of the arms (docs/ordered_shaft/README.md).
# Every arm is $BASE (default configs/local/polyline768.yaml) plus the overrides below; only the heads,
# the losses and the seed differ.
#
#   baseline  mask + tail / tip heatmaps only (no shaft heads); its ordered shaft is the post-processing
#             of its mask + heatmaps (post_* columns)
#   E1        + shaft fields (centerline heat + tail->tip tangent), decoded without learning
#   E2        + shaft fields + polyline head (ordered points, breaks, end types)
#   E4        + polyline head without the shaft fields
#   R1..R4    E2 + shape prior: R1 convex, R2 relaxed ellipse, R3 strict ellipse, R4 convex + relaxed ellipse
# Every evaluated run reports both its own ordered output (poly_*, not the baseline) and the
# mask + heatmap post-processing (post_*).
#
# Usage (from the repo root):
#   DRY_RUN=1 GPUS="0 1" bash scripts/launch_polyline.sh                          # print the plan only
#   nohup env GPUS="0 1" ARMS="baseline E1 E2 E4" SEEDS="29 42 127" \
#       bash scripts/launch_polyline.sh > outputs/polyline/launch.out 2>&1 &     # survives a closed ssh session
#   EVAL_ONLY=1 GPUS="0" bash scripts/launch_polyline.sh                          # re-evaluate trained runs
#   EVAL_ONLY=1 GPUS=cpu JOBS_CPU=2 bash scripts/launch_polyline.sh               # ... on the CPU (no GPU)
#
# Options (environment variables):
#   GPUS      required; CUDA device ids, space separated, or "cpu" (EVAL_ONLY only)
#   PER_GPU   concurrent runs per GPU (default 1; one 768-px run at batch 16 needs ~15-20 GiB)
#   SEEDS     default "29 42 127"
#   ARMS      default "baseline E1 E2 E4 R1 R2 R3 R4"
#   EPOCHS    default 40
#   WORKERS   data-loader workers per run (default: nproc / concurrent runs, max 8; more workers x prefetch
#             x the dense targets ran the box out of host memory before)
#   BASE      base config (default configs/local/polyline768.yaml)
#   ROOT      results root (default outputs/polyline) -> ROOT/<arm>_s<seed>/{best_model.pt,history.csv,train.log,
#             val_eval/, val_sequences/}
#   EVAL_ONLY 1 = no training; (re-)evaluate every finished run of ARMS x SEEDS, overwriting its evaluation
#   JOBS_CPU  with GPUS=cpu: concurrent evaluations (default 2), threads split between them
#
# Evaluation (val, final rule: heatmap peak > 0.3, majority over 5 frames; metrics in px of the 768-px input;
# val = splits/final_pieces). Runs whose history.csv already has EPOCHS rows are not retrained; unfinished
# runs are moved aside (<run>.incomplete.<date>).
# Monitor: tail -f outputs/polyline/launcher.log     Stop: pkill -f scripts/launch_polyline.sh; pkill -f scripts/train.py
set -uo pipefail

: "${GPUS:?set GPUS, e.g. GPUS=\"0 1\"}"
PER_GPU=${PER_GPU:-1}
SEEDS=${SEEDS:-"29 42 127"}
ARMS=${ARMS:-"baseline E1 E2 E4 R1 R2 R3 R4"}
EPOCHS=${EPOCHS:-40}
ROOT=${ROOT:-outputs/polyline}
BASE=${BASE:-configs/local/polyline768.yaml}
DRY_RUN=${DRY_RUN:-0}
EVAL_ONLY=${EVAL_ONLY:-0}

read -ra GPU_LIST <<< "$GPUS"
CPU=0
if [[ "${GPU_LIST[0]}" == cpu ]]; then
  [[ "$EVAL_ONLY" == 1 ]] || { echo "GPUS=cpu only with EVAL_ONLY=1"; exit 1; }
  CPU=1; PER_GPU=${JOBS_CPU:-2}
fi
LANES=$(( ${#GPU_LIST[@]} * PER_GPU ))
WORKERS=${WORKERS:-$(( $(nproc) / LANES > 8 ? 8 : $(nproc) / LANES ))}
THREADS=$(( $(nproc) / LANES > 0 ? $(nproc) / LANES : 1 ))

declare -A ARM=(
  [baseline]="shaft_fields=false polyline_head=false"
  [E1]="polyline_head=false"
  [E2]=""
  [E4]="shaft_fields=false"
  [R1]="poly_reg=convex"
  [R2]="poly_reg=ellipse"
  [R3]="poly_reg=ellipse_strict"
  [R4]="poly_reg=convex_ellipse"
)
EVAL_SET=(presence_source=heatmap presence_thresh=0.3 visibility_smoothing=majority majority_window=5
          metric_ref_size=768 "kp_tol_px=[9.0,6.0]" id_near_px=22.5
          train_json=splits/final_pieces/train.json val_json=splits/final_pieces/val.json
          test_json=splits/final_pieces/test.json)
[[ $CPU == 1 ]] && EVAL_SET+=(device=cpu amp=false)

for a in $ARMS; do
  [[ -n "${ARM[$a]+x}" ]] || { echo "unknown arm '$a'"; exit 1; }
done
[[ -f "$BASE" ]] || { echo "missing $BASE (cp configs/example_polyline.yaml $BASE, then edit the paths)"; exit 1; }
[[ -f splits/eligible_pieces/train.json && -f splits/final_pieces/val.json ]] || {
  echo "missing splits/eligible_pieces or splits/final_pieces (step 1 of docs/ordered_shaft/README.md)"; exit 1; }

mkdir -p "$ROOT"
QUEUE="$ROOT/.queue"; LOCK="$ROOT/.queue.lock"; LOG="$ROOT/launcher.log"
: > "$QUEUE"
for s in $SEEDS; do for a in $ARMS; do echo "$a $s" >> "$QUEUE"; done; done
N_JOBS=$(wc -l < "$QUEUE")
echo "plan: $N_JOBS jobs (${ARMS// /, } x seeds ${SEEDS// /, }), epochs=$EPOCHS$([[ $EVAL_ONLY == 1 ]] && echo ', evaluation only')"
echo "      [${GPUS}] x $PER_GPU = $LANES concurrent, $WORKERS workers each, results in $ROOT/"
if [[ "$DRY_RUN" == 1 ]]; then
  while read -r a s; do echo "  $a seed $s  <- $BASE ${ARM[$a]}  -> $ROOT/${a}_s${s}"; done < "$QUEUE"
  rm -f "$QUEUE"; exit 0
fi

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
finished() { [[ -f "$1/history.csv" ]] && (( $(wc -l < "$1/history.csv") - 1 >= EPOCHS )); }
devices() { [[ $CPU == 1 ]] && echo "" || echo "$1"; }

evaluate() {  # evaluate <gpu> <run dir>
  local gpu=$1 out=$2
  [[ $EVAL_ONLY != 1 && -f "$out/val_eval/summary_metrics.json" ]] && return 0
  CUDA_VISIBLE_DEVICES=$(devices "$gpu") OMP_NUM_THREADS=$THREADS \
    uv run python scripts/evaluate.py --config "$out/config.yaml" --split val --no-figures --out "$out" \
      --set "${EVAL_SET[@]}" checkpoint="$out/best_model.pt" num_workers="$WORKERS" > "$out/val_eval.log" 2>&1
}

run_job() {  # run_job <gpu> <arm> <seed>
  local gpu=$1 a=$2 s=$3 out="$ROOT/${2}_s${3}"
  if finished "$out"; then
    [[ $EVAL_ONLY == 1 ]] || log "[$gpu] $a s$s: already trained"
  elif [[ $EVAL_ONLY == 1 ]]; then
    log "[$gpu] $a s$s: not trained, skipped"; return
  else
    [[ -e "$out" ]] && { mv "$out" "$out.incomplete.$(date +%m%d_%H%M)"; log "[$gpu] $a s$s: moved unfinished run aside"; }
    mkdir -p "$out"
    log "[$gpu] $a s$s: training (${ARM[$a]:-no overrides})"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/train.py --config "$BASE" --set \
        seed="$s" output_dir="$out" epochs="$EPOCHS" num_workers="$WORKERS" ${ARM[$a]} > "$out/train.log" 2>&1
    finished "$out" || { log "[$gpu] $a s$s: TRAINING FAILED (see $out/train.log)"; return; }
    log "[$gpu] $a s$s: trained"
  fi
  evaluate "$gpu" "$out" \
    && log "[$gpu] $a s$s: evaluated -> $out/val_eval" || log "[$gpu] $a s$s: EVAL FAILED ($out/val_eval.log)"
}

lane() {
  local gpu=$1 job
  while true; do
    job=$(flock "$LOCK" bash -c 'head -n1 "$1"; sed -i 1d "$1"' _ "$QUEUE")
    [[ -z "$job" ]] && break
    run_job "$gpu" $job
  done
}

if [[ $CPU == 0 ]]; then
  for g in "${GPU_LIST[@]}"; do
    CUDA_VISIBLE_DEVICES=$g uv run python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null \
      || { echo "CUDA not available on GPU $g; aborting"; rm -f "$QUEUE"; exit 1; }
  done
fi
log "launching $N_JOBS jobs on $LANES lanes"
for g in "${GPU_LIST[@]}"; do
  for ((k = 0; k < PER_GPU; k++)); do lane "$g" & sleep 5; done
done
wait
log "all jobs done"
rm -f "$QUEUE" "$LOCK"
