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
#   outputs/samples/epoch_01/epoch_01_weight_sweep.jpg (rebuilt after every epoch before sync)
#   outputs/samples/epoch_00-10_compare.jpg
#   outputs/samples/cartesian_report.json (full epoch x weight x prompt/seed audit)
#   outputs/samples/pipeline.log (timestamped resume log)
#   outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-state/ (+ .prev backup)
# Environment:
#   EPOCHS=10 (default), SKIP_BASELINE=0, SKIP_TRAIN=0
#   SKIP_TRAIN=1 skips training only; it still validates existing checkpoints and
#   generates/repairs all sample grids and contact sheets from them.
#   WEIGHT_SWEEP="0.2 0.4 0.6 0.8 1.0 1.2"
#   AUTODL_SYNC_AFTER_EPOCH=0 (default; set 1 by autodl_run_epoch_comparison.sh to mirror outputs)
#   AUTODL_SYNC_DEST=/root/autodl-fs/tsukiyo_outputs
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/configs/train.env"

EPOCHS="${EPOCHS:-10}"
SAMPLES_ROOT="${SAMPLES_ROOT:-$PROJECT_DIR/outputs/samples}"
STATE_DIR="$OUTPUT_DIR/${OUTPUT_NAME}-state"
STATE_PREV="${STATE_DIR}.prev"
FINAL_UNNUM="$OUTPUT_DIR/${OUTPUT_NAME}.safetensors"
PROMPTS_FILE="$PROJECT_DIR/configs/eval_prompts.txt"
BASELINE_PROMPTS_FILE="${EVAL_BASELINE_PROMPTS:-$PROJECT_DIR/configs/eval_baseline_prompts.txt}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECK_DIR="$PROJECT_DIR/scripts/check_dir_complete.py"
CHECK_ARTIFACT="$PROJECT_DIR/scripts/check_epoch_artifact.py"
AUTODL_SYNC_AFTER_EPOCH="${AUTODL_SYNC_AFTER_EPOCH:-0}"
AUTODL_SYNC_DEST="${AUTODL_SYNC_DEST:-/root/autodl-fs/tsukiyo_outputs}"

mkdir -p "$SAMPLES_ROOT" "$OUTPUT_DIR"
LOG_FILE="$SAMPLES_ROOT/pipeline.log"

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE" 9>&-
}

upload_lora_to_hf() {
  local file="$1"
  [[ "${HF_UPLOAD_LORA:-0}" == "1" ]] || return 0
  if [[ ! -f "$file" ]]; then
    log "[orchestrate] ERROR: HuggingFace upload source missing: $file"
    exit 13
  fi
  log "[hf] uploading $(basename "$file") -> ${HF_LORA_REPO:-unset} (${HF_LORA_REPO_TYPE:-model}, private=${HF_LORA_PRIVATE:-1})"
  if ! bash "$PROJECT_DIR/scripts/upload_lora_to_hf.sh" "$file" 9>&- >>"$LOG_FILE" 2>&1; then
    log "[orchestrate] ERROR: HuggingFace upload failed for $file; local copy kept, rerun to retry"
    exit 13
  fi
  log "[hf] upload complete: $(basename "$file")"
}

if [[ "${LR_SCHEDULER:-constant}" != "constant" && "${ALLOW_NON_CONSTANT_LR:-0}" != "1" ]]; then
  log "[orchestrate] ERROR: epoch-by-epoch --resume is only equivalent to continuous training with LR_SCHEDULER=constant (got LR_SCHEDULER=${LR_SCHEDULER:-unset}). Set ALLOW_NON_CONSTANT_LR=1 only if you understand the LR schedule restarts each epoch."
  exit 2
fi

autodl_sync_back() {
  [[ "$AUTODL_SYNC_AFTER_EPOCH" == "1" ]] || return 0
  log "[sync] mirroring outputs -> $AUTODL_SYNC_DEST"
  if ! AUTODL_SYNC_DEST="$AUTODL_SYNC_DEST" bash "$PROJECT_DIR/scripts/autodl_sync_outputs.sh" "$AUTODL_SYNC_DEST" 9>&- >>"$LOG_FILE" 2>&1; then
    log "[orchestrate] ERROR: output mirror to $AUTODL_SYNC_DEST failed; local outputs kept at $OUTPUT_DIR and $SAMPLES_ROOT"
    exit 10
  fi
  log "[sync] mirror done"
}

# One orchestrator at a time; flock is released automatically if the shell dies.
LOCK_FILE="$PROJECT_DIR/outputs/.run_epoch_comparison.lock"
if command -v flock >/dev/null 2>&1; then
  exec 9>>"$LOCK_FILE"
  if ! flock -n 9; then
    echo "[orchestrate] another run_epoch_comparison.sh is already running (lock: $LOCK_FILE)" >&2
    exit 75
  fi
fi

# Close lock fd 9 in child commands: long-lived children (training/inference) must
# never keep the orchestrator lock alive after this main shell dies.
checkpoint_ok() {
  [[ -f "$1" ]] && "$PYTHON_BIN" "$CHECK_ARTIFACT" checkpoint "$1" --epoch "$2" >/dev/null 2>&1 9>&-
}

state_epoch() {
  "$PYTHON_BIN" "$CHECK_ARTIFACT" state "$1" 2>/dev/null 9>&- || true
}

dir_ok() {
  "$PYTHON_BIN" "$CHECK_DIR" "$1" --prompts "$PROMPTS_FILE" --quiet >/dev/null 2>&1 9>&-
}

atomic_copy_checkpoint() {
  local src="$1" dst="$2"
  local tmp
  tmp="$OUTPUT_DIR/.$(basename "$dst").tmp.$$"
  cp -f -- "$src" "$tmp"
  mv -f -- "$tmp" "$dst"
  sync "$dst" 2>/dev/null || sync || true
}

# Atomically replace a state directory by a validated copy of SRC.
# The destination is never left half-written if cp/mv is interrupted.
atomic_copy_state_dir() {
  local src="$1" dst="$2"
  local tmp="${dst}.tmp.$$" old="${dst}.old.$$"
  # Remove temp/old dirs left by an earlier killed run (only one orchestrator can run).
  rm -rf -- "${dst}.tmp."* "${dst}.old."* "$tmp" "$old"
  if ! cp -a -- "$src" "$tmp"; then
    rm -rf -- "$tmp"
    echo "[resume] ERROR: failed to copy state dir $src -> $tmp" >&2
    return 1
  fi
  if ! "$PYTHON_BIN" "$CHECK_ARTIFACT" state "$tmp" >/dev/null 2>&1 9>&-; then
    rm -rf -- "$tmp"
    echo "[resume] ERROR: copied state dir failed validation: $tmp" >&2
    return 1
  fi
  sync || true
  if [[ -e "$dst" ]]; then
    if ! mv -- "$dst" "$old"; then
      rm -rf -- "$tmp"
      echo "[resume] ERROR: failed to move old state dir aside: $dst" >&2
      return 1
    fi
  fi
  if ! mv -- "$tmp" "$dst"; then
    if [[ -e "$old" && ! -e "$dst" ]]; then
      mv -- "$old" "$dst" || true
    fi
    rm -rf -- "$tmp"
    echo "[resume] ERROR: failed to install copied state dir: $dst" >&2
    return 1
  fi
  sync || true
  rm -rf -- "$old"
  return 0
}

log "[orchestrate] start/resume EPOCHS=$EPOCHS output=$OUTPUT_DIR samples=$SAMPLES_ROOT hf_upload_lora=${HF_UPLOAD_LORA:-0} hf_repo=${HF_LORA_REPO:-unset}"

if [[ "${HF_UPLOAD_LORA:-0}" == "1" ]]; then
  log "[hf] preflight token/repo: repo=${HF_LORA_REPO:-unset} repo_type=${HF_LORA_REPO_TYPE:-model} private=${HF_LORA_PRIVATE:-1}"
  if ! bash "$PROJECT_DIR/scripts/upload_lora_to_hf.sh" --check 9>&- >>"$LOG_FILE" 2>&1; then
    log "[orchestrate] ERROR: HuggingFace preflight failed (set HF_TOKEN/HF_TOKEN_FILE with write access to ${HF_LORA_REPO:-unset}, or HF_UPLOAD_LORA=0)"
    exit 13
  fi
  log "[hf] preflight OK"
fi

if [[ "${SKIP_BASELINE:-0}" != "1" ]]; then
  base_dir="$SAMPLES_ROOT/epoch_00_baseline"
  # Baseline (vanilla base model, no LoRA) must NOT contain the LoRA trigger token:
  # same scenes/seeds/params as eval_prompts.txt minus the trigger (eval_baseline_prompts.txt).
  if "$PYTHON_BIN" "$CHECK_DIR" "$base_dir" --prompts "$BASELINE_PROMPTS_FILE" --quiet >/dev/null 2>&1 9>&-; then
    log "[resume] baseline complete, skip: $base_dir"
  else
    if [[ -d "$base_dir" ]]; then
      log "[resume] baseline incomplete, cleaning: $base_dir"
      rm -rf -- "$base_dir"
    fi
    log "[orchestrate] generating epoch 00 baseline (base model, no LoRA, no trigger) prompts=$BASELINE_PROMPTS_FILE"
    EVAL_PROMPTS="$BASELINE_PROMPTS_FILE" bash "$PROJECT_DIR/scripts/generate_anima_samples.sh" "$base_dir" 9>&-
    if ! "$PYTHON_BIN" "$CHECK_DIR" "$base_dir" --prompts "$BASELINE_PROMPTS_FILE" --quiet >/dev/null 2>&1 9>&-; then
      log "[orchestrate] ERROR: baseline generation incomplete: $base_dir"
      exit 8
    fi
  fi
  log "[samples] epoch 00 baseline ready: archiving baseline before training"
  autodl_sync_back
fi

for e in $(seq 1 "$EPOCHS"); do
  epoch_dir="$SAMPLES_ROOT/$(printf 'epoch_%02d' "$e")"
  ckpt="$OUTPUT_DIR/$(printf '%s-%06d.safetensors' "$OUTPUT_NAME" "$e")"
  log "[orchestrate] ===== epoch $e/$EPOCHS ====="

  if checkpoint_ok "$ckpt" "$e"; then
    log "[resume] epoch $e: valid numbered checkpoint exists, skip training"
  elif checkpoint_ok "$FINAL_UNNUM" "$e" && [[ "${SKIP_TRAIN:-0}" == "1" || "$(state_epoch "$STATE_DIR")" == "$e" ]]; then
    log "[resume] epoch $e: training already finished (unnumbered checkpoint epoch=$e), restoring numbered checkpoint"
    atomic_copy_checkpoint "$FINAL_UNNUM" "$ckpt"
    if ! checkpoint_ok "$ckpt" "$e"; then
      log "[orchestrate] ERROR: restored checkpoint validation failed: $ckpt"
      exit 5
    fi
  elif [[ "${SKIP_TRAIN:-0}" == "1" ]]; then
    log "[orchestrate] ERROR: SKIP_TRAIN=1 but epoch $e has no valid checkpoint: $ckpt"
    exit 5
  else
    if [[ -f "$ckpt" ]]; then
      log "[resume] epoch $e: removing invalid numbered checkpoint: $ckpt"
      rm -f -- "$ckpt"
    fi

    if [[ "$e" -eq 1 ]]; then
      # A fresh epoch 1 must not inherit a stale state or a stale backup from an older run.
      if [[ -d "$STATE_DIR" ]]; then
        log "[resume] epoch 1: moving stale/unusable state aside -> $STATE_DIR.stale"
        rm -rf -- "$STATE_DIR.stale"
        mv -- "$STATE_DIR" "$STATE_DIR.stale"
      fi
      if [[ -d "$STATE_PREV" ]]; then
        log "[resume] epoch 1: moving stale backup state aside -> $STATE_PREV.stale"
        rm -rf -- "$STATE_PREV.stale"
        mv -- "$STATE_PREV" "$STATE_PREV.stale"
      fi
      log "[train] epoch 1 starting from scratch"
      INITIAL_EPOCH=1 MAX_TRAIN_EPOCHS=1 SNAPSHOT_EPOCH_CKPT=1 SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 \
        bash "$PROJECT_DIR/scripts/train_anima_lora.sh" 9>&-
    else
      want_prev=$((e - 1))
      cur_state_e="$(state_epoch "$STATE_DIR")"
      if [[ "$cur_state_e" != "$want_prev" ]]; then
        prev_state_e="$(state_epoch "$STATE_PREV")"
        if [[ "$prev_state_e" == "$want_prev" ]]; then
          log "[resume] epoch $e: state dir unusable (epoch=${cur_state_e:-none}); restoring backup state epoch=$prev_state_e atomically"
          if ! atomic_copy_state_dir "$STATE_PREV" "$STATE_DIR"; then
            log "[orchestrate] ERROR: failed to restore state backup for epoch $e"
            exit 4
          fi
          cur_state_e="$(state_epoch "$STATE_DIR")"
          if [[ "$cur_state_e" != "$want_prev" ]]; then
            log "[orchestrate] ERROR: restored state still invalid for epoch $e (got=${cur_state_e:-none})"
            exit 4
          fi
        else
          log "[orchestrate] ERROR: epoch $e needs state epoch $want_prev (state=${cur_state_e:-none}, backup=${prev_state_e:-none}); cannot resume equivalently"
          exit 4
        fi
      fi

      # Preserve the last good state before sd-scripts overwrites it at the end of this epoch.
      # Keep an already-valid backup intact (covers a crash after backup but before training).
      prev_state_e="$(state_epoch "$STATE_PREV")"
      if [[ "$prev_state_e" != "$want_prev" ]]; then
        log "[resume] epoch $e: backing up valid state epoch=$cur_state_e -> $STATE_PREV (atomic)"
        if ! atomic_copy_state_dir "$STATE_DIR" "$STATE_PREV"; then
          log "[orchestrate] ERROR: failed to back up state before epoch $e"
          exit 4
        fi
      else
        log "[resume] epoch $e: valid backup state epoch=$want_prev already present, keeping it"
      fi
      log "[resume] epoch $e: resuming from state epoch=$cur_state_e"
      RESUME="$STATE_DIR" INITIAL_EPOCH="$e" MAX_TRAIN_EPOCHS="$e" SNAPSHOT_EPOCH_CKPT=1 SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 \
        bash "$PROJECT_DIR/scripts/train_anima_lora.sh" 9>&-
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

  upload_lora_to_hf "$ckpt"
  if [[ "$e" -eq "$EPOCHS" ]] && checkpoint_ok "$FINAL_UNNUM" "$e"; then
    upload_lora_to_hf "$FINAL_UNNUM"
  fi

  log "[samples] epoch $e: ensuring full Cartesian grid (6 weights x 8 prompt/seed)"
  WEIGHT_SWEEP_SKIP_EXISTING=1 bash "$PROJECT_DIR/scripts/generate_weight_sweep.sh" "$epoch_dir/weights" "$ckpt" 9>&-
  log "[samples] epoch $e: rebuilding per-epoch weight-sweep contact sheet before archiving"
  if ! "$PYTHON_BIN" "$PROJECT_DIR/scripts/make_weight_grid.py" "$SAMPLES_ROOT" 9>&-; then
    log "[orchestrate] ERROR: make_weight_grid failed for epoch $e"
    exit 11
  fi
  sync || true
  log "[samples] epoch $e: grid and epoch_$(printf '%02d' "$e")_weight_sweep.jpg complete"
  autodl_sync_back
done

if command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  log "[orchestrate] rebuilding contact sheets and Cartesian report"
  if ! "$PYTHON_BIN" "$PROJECT_DIR/scripts/make_weight_grid.py" "$SAMPLES_ROOT" 9>&-; then
    log "[orchestrate] ERROR: make_weight_grid failed"
    exit 11
  fi
  if ! "$PYTHON_BIN" "$PROJECT_DIR/scripts/make_epoch_grid.py" "$SAMPLES_ROOT" 9>&-; then
    log "[orchestrate] ERROR: make_epoch_grid failed"
    exit 11
  fi
  CHECK_ARGS=(
    "$SAMPLES_ROOT"
    --prompts "$PROMPTS_FILE"
    --weights "$WEIGHT_SWEEP"
    --epochs "$EPOCHS"
  )
  if [[ "${SKIP_BASELINE:-0}" == "1" ]]; then
    CHECK_ARGS+=(--skip-baseline)
  fi
  if ! "$PYTHON_BIN" "$PROJECT_DIR/scripts/check_sweep_cartesian.py" "${CHECK_ARGS[@]}" 9>&-; then
    log "[orchestrate] ERROR: Cartesian completeness check failed"
    exit 9
  fi
fi
autodl_sync_back
log "[orchestrate] done. samples: $SAMPLES_ROOT"