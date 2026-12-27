#!/usr/bin/env bash
# Resume-aware baseline + one-epoch-at-a-time training + full Cartesian sample generation.
# Re-run the same command after Ctrl-C / SSH disconnect / reboot: completed epochs and
# complete sample dirs are skipped, training resumes from the last state (with a .prev backup),
# partial sample dirs are cleaned/regenerated, and contact sheets/report are rebuilt at the end.
#
# Intended to run on the rented GPU machine from the project root:
#   bash scripts/run_epoch_comparison.sh
# Outputs:
#   outputs/samples/epoch_00_baseline/             (8 images, no LoRA)
#   outputs/samples/epoch_01/weights/w_0.20/ ... w_1.20/  (8 images per weight, 48 per epoch)
#   outputs/samples/epoch_01/epoch_01_weight_sweep.jpg
#   outputs/samples/epoch_00-10_compare.jpg
#   outputs/samples/cartesian_report.json (full epoch x weight x prompt/seed audit)
#   outputs/samples/pipeline.log (timestamped resume log)
#   outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-state/ (+ .prev backup)
# Environment:
#   EPOCHS=10 (default), SKIP_BASELINE=0, SKIP_TRAIN=0
#   WEIGHT_SWEEP="0.2 0.4 0.6 0.8 1.0 1.2"
#   AUTODL_SYNC_AFTER_EPOCH=0 (default; set 1 by autodl_run_epoch_comparison.sh to mirror outputs)
#   AUTODL_SYNC_DEST=/root/autodl-fs/tsukiyo_outputs
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/configs/train.env"

EPOCHS="${EPOCHS:-10}"
SAMPLES_ROOT="$PROJECT_DIR/outputs/samples"
STATE_DIR="$OUTPUT_DIR/${OUTPUT_NAME}-state"
STATE_PREV="${STATE_DIR}.prev"
FINAL_UNNUM="$OUTPUT_DIR/${OUTPUT_NAME}.safetensors"
PROMPTS_FILE="$PROJECT_DIR/configs/eval_prompts.txt"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECK_DIR="$PROJECT_DIR/scripts/check_dir_complete.py"
CHECK_ARTIFACT="$PROJECT_DIR/scripts/check_epoch_artifact.py"
AUTODL_SYNC_AFTER_EPOCH="${AUTODL_SYNC_AFTER_EPOCH:-0}"
AUTODL_SYNC_DEST="${AUTODL_SYNC_DEST:-/root/autodl-fs/tsukiyo_outputs}"

mkdir -p "$SAMPLES_ROOT" "$OUTPUT_DIR"
LOG_FILE="$SAMPLES_ROOT/pipeline.log"

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE"
}

autodl_sync_back() {
  [[ "$AUTODL_SYNC_AFTER_EPOCH" == "1" ]] || return 0
  log "[sync] mirroring outputs -> $AUTODL_SYNC_DEST"
  if ! AUTODL_SYNC_DEST="$AUTODL_SYNC_DEST" bash "$PROJECT_DIR/scripts/autodl_sync_outputs.sh" "$AUTODL_SYNC_DEST" >>"$LOG_FILE" 2>&1; then
    log "[orchestrate] ERROR: output mirror to $AUTODL_SYNC_DEST failed; local outputs kept at $OUTPUT_DIR and $SAMPLES_ROOT"
    exit 10
  fi
  log "[sync] mirror done"
}

# One orchestrator at a time; flock is released automatically if the shell dies.
LOCK_FILE="$PROJECT_DIR/outputs/.run_epoch_comparison.lock"
if command -v flock >/dev/null 2>&1; then
  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then
    echo "[orchestrate] another run_epoch_comparison.sh is already running (lock: $LOCK_FILE)" >&2
    exit 6
  fi
fi

checkpoint_ok() {
  [[ -f "$1" ]] && "$PYTHON_BIN" "$CHECK_ARTIFACT" checkpoint "$1" --epoch "$2" >/dev/null 2>&1
}

state_epoch() {
  "$PYTHON_BIN" "$CHECK_ARTIFACT" state "$1" 2>/dev/null || true
}

dir_ok() {
  "$PYTHON_BIN" "$CHECK_DIR" "$1" --prompts "$PROMPTS_FILE" --quiet >/dev/null 2>&1
}

atomic_copy_checkpoint() {
  local src="$1" dst="$2"
  local tmp
  tmp="$OUTPUT_DIR/.$(basename "$dst").tmp.$$"
  cp -f -- "$src" "$tmp"
  mv -f -- "$tmp" "$dst"
  sync "$dst" 2>/dev/null || sync || true
}

log "[orchestrate] start/resume EPOCHS=$EPOCHS output=$OUTPUT_DIR samples=$SAMPLES_ROOT"

if [[ "${SKIP_BASELINE:-0}" != "1" ]]; then
  base_dir="$SAMPLES_ROOT/epoch_00_baseline"
  if dir_ok "$base_dir"; then
    log "[resume] baseline complete, skip: $base_dir"
  else
    if [[ -d "$base_dir" ]]; then
      log "[resume] baseline incomplete, cleaning: $base_dir"
      rm -rf -- "$base_dir"
    fi
    log "[orchestrate] generating epoch 00 baseline (base model, no LoRA)"
    bash "$PROJECT_DIR/scripts/generate_anima_samples.sh" "$base_dir"
    if ! dir_ok "$base_dir"; then
      log "[orchestrate] ERROR: baseline generation incomplete: $base_dir"
      exit 8
    fi
  fi
fi

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  for e in $(seq 1 "$EPOCHS"); do
    epoch_dir="$SAMPLES_ROOT/$(printf 'epoch_%02d' "$e")"
    ckpt="$OUTPUT_DIR/$(printf '%s-%06d.safetensors' "$OUTPUT_NAME" "$e")"
    log "[orchestrate] ===== epoch $e/$EPOCHS ====="

    if checkpoint_ok "$ckpt" "$e"; then
      log "[resume] epoch $e: valid numbered checkpoint exists, skip training"
    elif checkpoint_ok "$FINAL_UNNUM" "$e"; then
      log "[resume] epoch $e: training already finished (unnumbered checkpoint epoch=$e), restoring numbered checkpoint"
      atomic_copy_checkpoint "$FINAL_UNNUM" "$ckpt"
      if ! checkpoint_ok "$ckpt" "$e"; then
        log "[orchestrate] ERROR: restored checkpoint validation failed: $ckpt"
        exit 5
      fi
    else
      if [[ -f "$ckpt" ]]; then
        log "[resume] epoch $e: removing invalid numbered checkpoint: $ckpt"
        rm -f -- "$ckpt"
      fi

      if [[ "$e" -eq 1 ]]; then
        if [[ -d "$STATE_DIR" ]]; then
          log "[resume] epoch 1: moving stale/unusable state aside -> $STATE_DIR.stale"
          rm -rf -- "$STATE_DIR.stale"
          mv -- "$STATE_DIR" "$STATE_DIR.stale"
        fi
        log "[train] epoch 1 starting from scratch"
        INITIAL_EPOCH=1 MAX_TRAIN_EPOCHS=1 SNAPSHOT_EPOCH_CKPT=1 SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 \
          bash "$PROJECT_DIR/scripts/train_anima_lora.sh"
      else
        want_prev=$((e - 1))
        cur_state_e="$(state_epoch "$STATE_DIR")"
        if [[ "$cur_state_e" != "$want_prev" ]]; then
          prev_state_e="$(state_epoch "$STATE_PREV")"
          if [[ "$prev_state_e" == "$want_prev" ]]; then
            log "[resume] epoch $e: state dir unusable (epoch=${cur_state_e:-none}); restoring backup state epoch=$prev_state_e"
            rm -rf -- "$STATE_DIR"
            cp -a -- "$STATE_PREV" "$STATE_DIR"
            cur_state_e="$prev_state_e"
          else
            log "[orchestrate] ERROR: epoch $e needs state epoch $want_prev (state=${cur_state_e:-none}, backup=${prev_state_e:-none}); cannot resume equivalently"
            exit 4
          fi
        fi

        # Preserve the last good state before sd-scripts overwrites it at the end of this epoch.
        rm -rf -- "$STATE_PREV"
        cp -a -- "$STATE_DIR" "$STATE_PREV"
        log "[resume] epoch $e: resuming from state epoch=$cur_state_e"
        RESUME="$STATE_DIR" INITIAL_EPOCH="$e" MAX_TRAIN_EPOCHS="$e" SNAPSHOT_EPOCH_CKPT=1 SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 \
          bash "$PROJECT_DIR/scripts/train_anima_lora.sh"
      fi

      # Fallback if training finished but the numbered snapshot was interrupted.
      if ! checkpoint_ok "$ckpt" "$e" && checkpoint_ok "$FINAL_UNNUM" "$e"; then
        log "[resume] epoch $e: numbered snapshot missing, copying valid unnumbered checkpoint"
        atomic_copy_checkpoint "$FINAL_UNNUM" "$ckpt"
      fi
      if ! checkpoint_ok "$ckpt" "$e"; then
        log "[orchestrate] ERROR: expected valid checkpoint not found for epoch $e: $ckpt"
        exit 5
      fi
      log "[train] epoch $e: valid checkpoint ready: $ckpt"
    fi

    log "[samples] epoch $e: ensuring full Cartesian grid (6 weights x 8 prompt/seed)"
    WEIGHT_SWEEP_SKIP_EXISTING=1 bash "$PROJECT_DIR/scripts/generate_weight_sweep.sh" "$epoch_dir/weights" "$ckpt"
    sync || true
    log "[samples] epoch $e: grid complete"
    autodl_sync_back
  done
fi

if command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  log "[orchestrate] rebuilding contact sheets and Cartesian report"
  "$PYTHON_BIN" "$PROJECT_DIR/scripts/make_weight_grid.py" "$SAMPLES_ROOT" || log "[orchestrate] warning: make_weight_grid failed"
  "$PYTHON_BIN" "$PROJECT_DIR/scripts/make_epoch_grid.py" "$SAMPLES_ROOT" || log "[orchestrate] warning: make_epoch_grid failed"
  CHECK_ARGS=(
    "$SAMPLES_ROOT"
    --prompts "$PROMPTS_FILE"
    --weights "$WEIGHT_SWEEP"
    --epochs "$EPOCHS"
  )
  if [[ "${SKIP_BASELINE:-0}" == "1" ]]; then
    CHECK_ARGS+=(--skip-baseline)
  fi
  if ! "$PYTHON_BIN" "$PROJECT_DIR/scripts/check_sweep_cartesian.py" "${CHECK_ARGS[@]}"; then
    log "[orchestrate] ERROR: Cartesian completeness check failed"
    exit 9
  fi
fi
autodl_sync_back
log "[orchestrate] done. samples: $SAMPLES_ROOT"