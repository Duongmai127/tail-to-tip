#!/usr/bin/env bash
# Test-split evaluation of the trained external baselines (HRNet, nnU-Net). It trains nothing: it loads the
# checkpoints that scripts/run_baselines.sh produced and runs the same evaluation it used on val, with
# --split test, so the numbers compare one-to-one with val_eval.
#
#   APPROACH=hrnet   ROOT/hrnet_s<SEED>/best_model.pt                            -> compare as hrnet:poly
#   APPROACH=nnunet  NNUNET_DIR/results/Dataset501_NeedleShaft/<trainer>__nnUNetPlans__2d/fold_0/<checkpoint>
#                                                                                -> compare as nnunet:post
#   APPROACH=both    (default) HRNet first, then nnU-Net
#   APPROACH=E2 (baseline, E1, E4)  the study's own arms: ROOT/<arm>_s<SEED>/best_model.pt -> E2:poly, baseline:post
#   APPROACH="baseline E2 hrnet nnunet"  several, in that order
#
# Checkpoints trained elsewhere (Colab) work: the model is built from BASE (+ the arm's switches) and only the
# weights come from the run folder, so the run's own config.yaml (Colab paths) is not needed.
#
# Usage (from the repo root):
#   SMOKE=1 bash scripts/run_baseline_test.sh                                   # first 48 test frames only
#   nohup env SEED=29 bash scripts/run_baseline_test.sh > outputs/polyline/test_s29.out 2>&1 &
#   uv run --no-sync python scripts/compare_polyline_val.py --split test --root outputs/polyline \
#       --runs baseline:post E1:poly E2:poly nnunet:post hrnet:poly --ref baseline:post
#
# Results: ROOT/<approach>_s<seed>/{test_eval,test_sequences,test_eval.log}
#          (SMOKE=1: ROOT/<approach>_s<seed>/test_smoke/{test_eval,test_sequences,test_eval.log})
#
# Options (environment variables; the defaults match run_baselines.sh):
#   APPROACH  hrnet | nnunet | both | baseline | E1 | E2 | E4, space separated (default both)
#   SEED      default 29 (names the run folders)
#   GPU       CUDA device id, default 0               BASE  default configs/local/polyline768.yaml
#   ROOT      results root, default outputs/polyline
#   TEST_JSON test split, default splits/final_pieces/test.json
#   NNUNET_TRAINER   default nnUNetTrainer_100epochs  NNUNET_DIR   default ~/nnunet
#   NNUNET_VENV      default ~/venv-nnunet            NNUNET_CKPT  default checkpoint_best.pth (as on val)
#   WORKERS   data-loader workers, default min(nproc, 12)
#   SMOKE     1 = evaluate only the first 48 test frames, into a separate test_smoke/ folder
#   SPLIT     test (default) | val: val writes ROOT/<run>/{val_eval,val_sequences,val_eval.log}, replacing
#             the run's val results (e.g. to re-score E1 after a decoder change)
#   EXTRA     extra config overrides for every run, space separated, e.g. EXTRA="field_smooth_px=0"
set -euo pipefail

APPROACH=${APPROACH:-both}
SEED=${SEED:-29}
GPU=${GPU-0}                                   # "" = no GPU (CPU)
BASE=${BASE:-configs/local/polyline768.yaml}
ROOT=${ROOT:-outputs/polyline}
TEST_JSON=${TEST_JSON:-splits/final_pieces/test.json}
NNUNET_TRAINER=${NNUNET_TRAINER:-nnUNetTrainer_100epochs}
NNUNET_DIR=${NNUNET_DIR:-$HOME/nnunet}
NNUNET_VENV=${NNUNET_VENV:-$HOME/venv-nnunet}
NNUNET_CKPT=${NNUNET_CKPT:-checkpoint_best.pth}
WORKERS=${WORKERS:-$(( $(nproc) > 12 ? 12 : $(nproc) ))}
SMOKE=${SMOKE:-0}
SPLIT=${SPLIT:-test}
EXTRA=${EXTRA:-}
VAL_JSON=splits/final_pieces/val.json

[[ -f "$BASE" ]] || { echo "missing $BASE"; exit 1; }
[[ $SPLIT == test || $SPLIT == val ]] || { echo "SPLIT must be test or val"; exit 1; }
JSON=$([[ $SPLIT == val ]] && echo "$VAL_JSON" || echo "$TEST_JSON")
[[ -f "$JSON" ]] || { echo "missing $JSON"; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
log() { echo "$(date '+%F %T') $*"; }

# Same evaluation settings as the val run in run_baselines.sh, with the test split added.
EVAL_SET=(presence_source=heatmap presence_thresh=0.3 visibility_smoothing=majority majority_window=5
          metric_ref_size=768 "kp_tol_px=[9.0,6.0]" id_near_px=22.5 val_json="$VAL_JSON"
          test_json="$TEST_JSON" num_workers="$WORKERS")
read -ra EXTRA_SET <<< "$EXTRA"
EVAL_SET+=("${EXTRA_SET[@]}")
TRAIN_SET=(num_workers="$WORKERS")

summary() {   # the same headline metrics run_baselines.sh prints
  tail -n 40 "$1" | grep -E "^  (dice|tail_f1|tip_f1|(poly|post)_(curve_f1@5|break_f1|curv_mae_per_kpx|turn_err_deg)) " || true
}

# where a run's results go (a subfolder for SMOKE, so a smoke run never overwrites the real one)
results_dir() {
  local run=$1
  if [[ $SMOKE == 1 ]]; then
    mkdir -p "$run/${SPLIT}_smoke"
    uv run --no-sync python - "$JSON" "$run/${SPLIT}_smoke/$SPLIT.json" <<'EOF'
import json, sys
json.dump(json.load(open(sys.argv[1]))[:48], open(sys.argv[2], "w"))
EOF
    echo "$run/${SPLIT}_smoke"
  else
    echo "$run"
  fi
}

run_hrnet() {
  local run=$ROOT/hrnet_s$SEED
  [[ -f "$run/best_model.pt" ]] || { log "hrnet: no $run/best_model.pt (copy it from Drive)"; return 1; }
  local out args=(output_dir="$run" "${EVAL_SET[@]}")      # evaluate loads <output_dir>/best_model.pt
  out=$(results_dir "$run")
  [[ $SMOKE == 1 ]] && args+=("${SPLIT}_json=$out/$SPLIT.json")
  log "hrnet: evaluating $run/best_model.pt on $JSON -> $out/${SPLIT}_eval.log"
  uv run --no-sync python scripts/baseline_hrnet.py evaluate --config "$BASE" --out "$out" \
      --split "$SPLIT" --set "${args[@]}" > "$out/${SPLIT}_eval.log" 2>&1 || return 1
  summary "$out/${SPLIT}_eval.log"
  log "hrnet: done -> $out/${SPLIT}_eval"
}

run_nnunet() {
  local run=$ROOT/nnunet_s$SEED
  local folder=$NNUNET_DIR/results/Dataset501_NeedleShaft/${NNUNET_TRAINER}__nnUNetPlans__2d
  [[ -f "$folder/fold_0/$NNUNET_CKPT" ]] || { log "nnunet: no $folder/fold_0/$NNUNET_CKPT (copy it from Drive)"; return 1; }
  if [[ ! -x "$NNUNET_VENV/bin/nnUNetv2_train" ]]; then      # same environment as run_baselines.sh
    log "nnunet: creating $NNUNET_VENV (project lock + nnunetv2)"
    UV_PROJECT_ENVIRONMENT="$NNUNET_VENV" uv sync --frozen || return 1
    uv pip install -q --python "$NNUNET_VENV/bin/python" "nnunetv2==2.6.2" || return 1
  fi
  if ! "$NNUNET_VENV/bin/python" -c "import cv2; cv2.ximgproc.thinning" 2>/dev/null; then
    log "nnunet: cv2.ximgproc missing in $NNUNET_VENV: reinstalling opencv-contrib-python last"
    uv pip install -q --python "$NNUNET_VENV/bin/python" --reinstall --no-deps opencv-python-headless==5.0.0.93
    uv pip install -q --python "$NNUNET_VENV/bin/python" --reinstall --no-deps opencv-contrib-python==5.0.0.93
  fi
  mkdir -p "$run"
  export nnUNet_raw=$NNUNET_DIR/raw nnUNet_preprocessed=$NNUNET_DIR/preprocessed nnUNet_results=$NNUNET_DIR/results
  local out args=("${TRAIN_SET[@]}" "${EVAL_SET[@]}")
  out=$(results_dir "$run")
  [[ $SMOKE == 1 ]] && args+=("${SPLIT}_json=$out/$SPLIT.json")
  log "nnunet: evaluating $folder/fold_0/$NNUNET_CKPT on $JSON -> $out/${SPLIT}_eval.log"
  "$NNUNET_VENV/bin/python" scripts/baseline_nnunet.py evaluate --config "$BASE" --model-dir "$folder" \
      --checkpoint "$NNUNET_CKPT" --out "$out" --split "$SPLIT" --set "${args[@]}" > "$out/${SPLIT}_eval.log" 2>&1 || return 1
  summary "$out/${SPLIT}_eval.log"
  log "nnunet: done -> $out/${SPLIT}_eval"
}

# the study's own arms (scripts/launch_polyline.sh): BASE + the arm's head switches, weights from the run folder
run_arm() {
  local arm=$1 run=$ROOT/$1_s$SEED sw
  case $arm in
    baseline) sw=(shaft_fields=false polyline_head=false) ;;
    E1)       sw=(polyline_head=false) ;;
    E2)       sw=() ;;
    E4)       sw=(shaft_fields=false) ;;
  esac
  [[ -f "$run/best_model.pt" ]] || { log "$arm: no $run/best_model.pt (copy it from Drive)"; return 1; }
  local out args=("${sw[@]}" "${EVAL_SET[@]}")
  out=$(results_dir "$run")
  [[ $SMOKE == 1 ]] && args+=("${SPLIT}_json=$out/$SPLIT.json")
  log "$arm: evaluating $run/best_model.pt on $JSON -> $out/${SPLIT}_eval.log"
  uv run --no-sync python scripts/evaluate.py --config "$BASE" --checkpoint "$run/best_model.pt" --split "$SPLIT" \
      --no-figures --out "$out" --set "${args[@]}" > "$out/${SPLIT}_eval.log" 2>&1 || return 1
  summary "$out/${SPLIT}_eval.log"
  log "$arm: done -> $out/${SPLIT}_eval"
}

todo=()
for a in $APPROACH; do
  case $a in
    both) todo+=(hrnet nnunet) ;;
    hrnet|nnunet|baseline|E1|E2|E4) todo+=("$a") ;;
    *) echo "APPROACH: unknown '$a' (hrnet, nnunet, both, baseline, E1, E2, E4)"; exit 1 ;;
  esac
done

log "$SPLIT split $JSON, seed $SEED, GPU ${GPU:-none}, $WORKERS workers"
failed=()
for a in "${todo[@]}"; do
  case $a in hrnet|nnunet) f=run_$a ;; *) f="run_arm $a" ;; esac
  $f || { failed+=("$a"); log "$a: FAILED (see its ${SPLIT}_eval.log)"; }
done
[[ ${#failed[@]} -eq 0 ]] || { log "failed: ${failed[*]}"; exit 1; }
log "all done"
