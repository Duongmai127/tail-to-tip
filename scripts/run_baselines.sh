#!/usr/bin/env bash
# External baselines on one GPU machine (e.g. Thunder): the same steps as colab_baselines.py, run from
# the repo root with its environment and configs/local/polyline768.yaml (path_remap to the data).
#
#   APPROACH=hrnet   HRNet-W32, the 16 ordered shaft points as heatmaps        -> compare as hrnet:poly
#   APPROACH=nnunet  nnU-Net 2D + the repo's mask + heatmap post-processing     -> compare as nnunet:post
#   APPROACH=transunet  TransUNet (R50-ViT-B/16, ImageNet-21k) + the same post-processing -> transunet:post
#   APPROACH=sam     SAM ViT-B, prompt-free, LoRA + mask decoder (SAMed) + post-processing -> sam:post
#                    (both: scripts/baseline_seg.py; SEG_ARGS e.g. "--batch-size 4" or "--grad-ckpt")
#   APPROACH=midpose MID-POSE's pose branch (HRNetV2p-W32 YOLO-pose, the authors' recipe), 16 ordered
#                    points per needle                                           -> compare as midpose:poly
#
# Usage (from the repo root; nohup keeps it running after the ssh session closes):
#   SMOKE=1 APPROACH=hrnet bash scripts/run_baselines.sh                       # ~10 min check, 96 frames
#   nohup env APPROACH=hrnet SEED=29 bash scripts/run_baselines.sh > outputs/polyline/hrnet_s29.out 2>&1 &
#   nohup env APPROACH=nnunet bash scripts/run_baselines.sh > outputs/polyline/nnunet_s29.out 2>&1 &
#   tail -f outputs/polyline/hrnet_s29/train.log        (nnU-Net: outputs/polyline/nnunet_s29/train.log)
#
# Options (environment variables):
#   APPROACH  hrnet | nnunet (required)        SEED  default 29 (nnU-Net is not seeded: names the run)
#   GPU       CUDA device id, default 0        BASE  default configs/local/polyline768.yaml
#   ROOT      results root, default outputs/polyline -> ROOT/<approach>_s<seed>/{val_eval,val_sequences,*.log}
#   EPOCHS    HRNet / TransUNet / SAM epochs, default 40         NNUNET_TRAINER  default nnUNetTrainer_100epochs (100 x 250 it)
#   NNUNET_DIR  nnU-Net raw / preprocessed / results, default ~/nnunet (preprocessed ~30 GB)
#   NNUNET_VENV environment for nnU-Net, default ~/venv-nnunet: a second copy of the project environment
#             (uv.lock) plus nnunetv2, so .venv is not changed (nnunetv2 would downgrade timm there)
#   NNUNET_COMPILE  t | f, default t (nnU-Net's torch.compile; set f if it errors)
#   MIDPOSE_VENV  default ~/venv-midpose (project lock + ultralytics' dependencies; MID-POSE/ultralytics is
#             imported through PYTHONPATH)       MIDPOSE_EPOCHS  default 80 (the authors' recipe)
#   MIDPOSE_DET_CKPT  default MID-POSE/checkpoints/faster_rcnn_hrnetv2p_w32_2x_coco.pth (backbone init)
#   WORKERS   data-loader workers, default min(nproc, 12)
#   SMOKE     1 = 96 train / 48 val / 48 eval frames, 1 epoch (nnU-Net: nnUNetTrainer_1epoch, dataset 599)
# Reruns: a finished HRNet run is only re-evaluated; nnU-Net continues from its last checkpoint (--c).
set -euo pipefail

APPROACH=${APPROACH:?set APPROACH=hrnet, nnunet, transunet, sam or midpose}
SEED=${SEED:-29}
GPU=${GPU-0}                                   # "" = no GPU (CPU)
BASE=${BASE:-configs/local/polyline768.yaml}
ROOT=${ROOT:-outputs/polyline}
EPOCHS=${EPOCHS:-40}
NNUNET_TRAINER=${NNUNET_TRAINER:-nnUNetTrainer_100epochs}
NNUNET_DIR=${NNUNET_DIR:-$HOME/nnunet}
NNUNET_VENV=${NNUNET_VENV:-$HOME/venv-nnunet}
NNUNET_COMPILE=${NNUNET_COMPILE:-t}
WORKERS=${WORKERS:-$(( $(nproc) > 12 ? 12 : $(nproc) ))}
SMOKE=${SMOKE:-0}
SEG_ARGS=${SEG_ARGS:-}
MIDPOSE_VENV=${MIDPOSE_VENV:-$HOME/venv-midpose}
MIDPOSE_EPOCHS=${MIDPOSE_EPOCHS:-80}
MIDPOSE_DET_CKPT=${MIDPOSE_DET_CKPT:-$PWD/MID-POSE/checkpoints/faster_rcnn_hrnetv2p_w32_2x_coco.pth}

[[ -f "$BASE" ]] || { echo "missing $BASE (cp configs/example_polyline.yaml $BASE, then set path_remap)"; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
NAME=${APPROACH}_s${SEED}
if [[ $SMOKE == 1 ]]; then NAME=${NAME}_smoke; fi
OUT=$ROOT/$NAME
mkdir -p "$OUT"
EVAL_SET=(presence_source=heatmap presence_thresh=0.3 visibility_smoothing=majority majority_window=5
          metric_ref_size=768 "kp_tol_px=[9.0,6.0]" id_near_px=22.5 val_json=splits/final_pieces/val.json
          num_workers="$WORKERS")
TRAIN_SET=(num_workers="$WORKERS")
log() { echo "$(date '+%F %T') $*"; }

if [[ $SMOKE == 1 ]]; then                        # small copies of the split JSONs
  mkdir -p "$OUT/smoke_splits"
  uv run --no-sync python - "$OUT/smoke_splits" <<'EOF'
import json, sys
for src, n, dst in (("splits/eligible_pieces/train.json", 96, "train.json"), ("splits/eligible_pieces/val.json", 48, "val.json"),
                    ("splits/final_pieces/val.json", 48, "eval.json")):
    json.dump(json.load(open(src))[:n], open(f"{sys.argv[1]}/{dst}", "w"))
EOF
  TRAIN_SET+=(train_json="$OUT/smoke_splits/train.json" val_json="$OUT/smoke_splits/val.json")
  EVAL_SET+=(val_json="$OUT/smoke_splits/eval.json")
  EPOCHS=1; NNUNET_TRAINER=nnUNetTrainer_1epoch; MIDPOSE_EPOCHS=1
fi
log "$NAME on GPU ${GPU:-none}, $WORKERS workers -> $OUT"

if [[ $APPROACH == hrnet || $APPROACH == transunet || $APPROACH == sam ]]; then
  if [[ $APPROACH == hrnet ]]; then PY=(scripts/baseline_hrnet.py); ARGS=()
  else PY=(scripts/baseline_seg.py); ARGS=(--arch "$APPROACH"); fi
  read -ra SEG_EXTRA <<< "$SEG_ARGS"
  if [[ -f "$OUT/history.csv" ]] && (( $(wc -l < "$OUT/history.csv") - 1 >= EPOCHS )); then
    log "already trained: evaluating only"
  else
    rm -f "$OUT/history.csv" "$OUT/best_model.pt" "$OUT/last_model.pt"
    log "training ($EPOCHS epochs) -> $OUT/train.log"
    uv run --no-sync python "${PY[@]}" train "${ARGS[@]}" "${SEG_EXTRA[@]}" --config "$BASE" \
        --set seed="$SEED" output_dir="$OUT" epochs="$EPOCHS" "${TRAIN_SET[@]}" > "$OUT/train.log" 2>&1
  fi
  log "evaluating -> $OUT/val_eval.log"
  uv run --no-sync python "${PY[@]}" evaluate "${ARGS[@]}" --config "$OUT/config.yaml" --out "$OUT" \
      --set "${EVAL_SET[@]}" > "$OUT/val_eval.log" 2>&1

elif [[ $APPROACH == nnunet ]]; then
  # nnU-Net's environment: the project's locked packages + nnunetv2, in its own venv
  if [[ ! -x "$NNUNET_VENV/bin/nnUNetv2_train" ]]; then
    log "creating $NNUNET_VENV (project lock + nnunetv2)"
    UV_PROJECT_ENVIRONMENT="$NNUNET_VENV" uv sync --frozen
    uv pip install -q --python "$NNUNET_VENV/bin/python" "nnunetv2==2.6.2"
  fi
  if ! "$NNUNET_VENV/bin/python" -c "import cv2; cv2.ximgproc.thinning" 2>/dev/null; then
    log "cv2.ximgproc missing in $NNUNET_VENV: reinstalling opencv-contrib-python last"
    uv pip install -q --python "$NNUNET_VENV/bin/python" --reinstall --no-deps opencv-python-headless==5.0.0.93
    uv pip install -q --python "$NNUNET_VENV/bin/python" --reinstall --no-deps opencv-contrib-python==5.0.0.93
    "$NNUNET_VENV/bin/python" -c "import cv2; cv2.ximgproc.thinning"
  fi
  PY="$NNUNET_VENV/bin/python"
  BIN="$NNUNET_VENV/bin"
  DID=$([[ $SMOKE == 1 ]] && echo 599 || echo 501)
  DNAME=Dataset${DID}_NeedleShaft
  export nnUNet_raw=$NNUNET_DIR/raw nnUNet_preprocessed=$NNUNET_DIR/preprocessed nnUNet_results=$NNUNET_DIR/results$([[ $SEED == 29 ]] || echo _s$SEED)   # one folder per run (nnU-Net is unseeded)
  export nnUNet_n_proc_DA=$WORKERS nnUNet_compile=$NNUNET_COMPILE
  FOLDER=$nnUNet_results/$DNAME/${NNUNET_TRAINER}__nnUNetPlans__2d
  if [[ -f "$FOLDER/fold_0/checkpoint_final.pth" ]]; then
    log "already trained: evaluating only"
  else
    if [[ ! -f "$nnUNet_raw/$DNAME/dataset.json" ]]; then
      log "export -> $nnUNet_raw/$DNAME"
      "$PY" scripts/baseline_nnunet.py export --config "$BASE" --raw "$nnUNet_raw" --dataset-id "$DID" \
          --workers "$WORKERS" --set "${TRAIN_SET[@]}" > "$OUT/nnunet_export.log" 2>&1
    fi
    if [[ ! -f "$nnUNet_preprocessed/$DNAME/nnUNetPlans.json" ]]; then
      log "plan + preprocess ($(df -h --output=avail "$HOME" | tail -1 | tr -d ' ') free; needs ~30 GB)"
      "$BIN/nnUNetv2_plan_and_preprocess" -d "$DID" -c 2d --verify_dataset_integrity -np 8 \
          > "$OUT/nnunet_preprocess.log" 2>&1
    fi
    cp "$nnUNet_raw/$DNAME/splits_final.json" "$nnUNet_preprocessed/$DNAME/"
    RESUME=(); [[ -f "$FOLDER/fold_0/checkpoint_latest.pth" ]] && RESUME=(--c)
    log "training $NNUNET_TRAINER ${RESUME[*]} -> $OUT/train.log"
    "$BIN/nnUNetv2_train" "$DID" 2d 0 -tr "$NNUNET_TRAINER" "${RESUME[@]}" >> "$OUT/train.log" 2>&1
  fi
  log "evaluating -> $OUT/val_eval.log"
  "$PY" scripts/baseline_nnunet.py evaluate --config "$BASE" --model-dir "$FOLDER" --out "$OUT" \
      --set "${TRAIN_SET[@]}" "${EVAL_SET[@]}" > "$OUT/val_eval.log" 2>&1
elif [[ $APPROACH == midpose ]]; then
  # MID-POSE's environment: the project's locked packages + ultralytics' dependencies; the authors' modified
  # ultralytics (MID-POSE/ultralytics) comes first on PYTHONPATH
  export PYTHONPATH=$PWD/MID-POSE MIDPOSE_DET_CKPT
  if ! "$MIDPOSE_VENV/bin/python" -c "import ultralytics, cv2; cv2.ximgproc.thinning" 2>/dev/null; then
    log "creating $MIDPOSE_VENV (project lock + ultralytics' dependencies)"
    UV_PROJECT_ENVIRONMENT="$MIDPOSE_VENV" uv sync --frozen
    uv pip install -q --python "$MIDPOSE_VENV/bin/python" requests psutil py-cpuinfo "ultralytics-thop>=2.0"
  fi
  [[ -f $MIDPOSE_DET_CKPT ]] || { echo "missing $MIDPOSE_DET_CKPT (COCO faster_rcnn_hrnetv2p_w32_2x)"; exit 1; }
  PY="$MIDPOSE_VENV/bin/python"
  DATA=$([[ $SMOKE == 1 ]] && echo "$OUT/data" || echo outputs/midpose_data)    # shared by the seeds
  mkdir -p "$(dirname "$DATA")"
  (                                                  # one export at a time: seeds launched together wait here
    flock 9
    if [[ ! -f $DATA/data.yaml ]]; then
      log "export -> $DATA (YOLO-pose layout, links to the frames)"
      "$PY" scripts/baseline_midpose.py export --config "$BASE" --data "$DATA" --set "${TRAIN_SET[@]}" \
          > "$OUT/export.log" 2>&1
    fi
  ) 9> "$DATA.lock"
  if [[ -f "$OUT/yolo/results.csv" ]] && (( $(wc -l < "$OUT/yolo/results.csv") - 1 >= MIDPOSE_EPOCHS )); then
    log "already trained: evaluating only"
  else
    log "training ($MIDPOSE_EPOCHS epochs) -> $OUT/train.log"
    "$PY" scripts/baseline_midpose.py train --config "$BASE" --data "$DATA" \
        --set seed="$SEED" output_dir="$OUT" epochs="$MIDPOSE_EPOCHS" "${TRAIN_SET[@]}" > "$OUT/train.log" 2>&1
    grep -m1 "Will load" "$OUT/train.log" || { echo "backbone checkpoint not loaded (see $OUT/train.log)"; exit 1; }
  fi
  log "evaluating -> $OUT/val_eval.log"
  "$PY" scripts/baseline_midpose.py evaluate --config "$OUT/config.yaml" --out "$OUT" \
      --set "${EVAL_SET[@]}" > "$OUT/val_eval.log" 2>&1
else
  echo "APPROACH must be hrnet, nnunet, transunet, sam or midpose"; exit 1
fi

tail -n 40 "$OUT/val_eval.log" | grep -E "^  (dice|tail_f1|tip_f1|(poly|post)_(curve_f1@5|break_f1|curv_mae_per_kpx|turn_err_deg)) " || true
log "done -> $OUT"
