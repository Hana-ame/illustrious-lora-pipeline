#!/usr/bin/env bash
# Baseline + one-epoch-at-a-time training + fixed-prompt sample generation.
# Each epoch also generates a LoRA multiplier sweep (default 0.2..1.2) for a 4-image subset.
# Intended to run on the rented GPU machine from the project root:
#   bash scripts/run_epoch_comparison.sh
# Outputs:
#   outputs/samples/epoch_00_baseline
#   outputs/samples/epoch_01/weights/w_0.20 ... epoch_01/full_w_1.00 ...
#   outputs/samples/epoch_01/epoch_01_weight_sweep.jpg
#   outputs/samples/epoch_00-05_compare.jpg
#   outputs/samples/cartesian_report.json (full epoch x weight x prompt/seed audit)
# Environment:
#   EPOCHS=10 (default), SKIP_BASELINE=0, SKIP_TRAIN=0
#   WEIGHT_SWEEP="0.2 0.4 0.6 0.8 1.0 1.2"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/configs/train.env"

EPOCHS="${EPOCHS:-10}"
SAMPLES_ROOT="$PROJECT_DIR/outputs/samples"
STATE_DIR="$OUTPUT_DIR/${OUTPUT_NAME}-state"

mkdir -p "$SAMPLES_ROOT" "$OUTPUT_DIR"

if [[ "${SKIP_BASELINE:-0}" != "1" ]]; then
  echo "[orchestrate] generating epoch 00 baseline (base model, no LoRA)"
  bash "$PROJECT_DIR/scripts/generate_anima_samples.sh" "$SAMPLES_ROOT/epoch_00_baseline"
fi

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  for e in $(seq 1 "$EPOCHS"); do
    epoch_dir="$SAMPLES_ROOT/$(printf 'epoch_%02d' "$e")"
    ckpt="$OUTPUT_DIR/$(printf '%s-%06d.safetensors' "$OUTPUT_NAME" "$e")"
    echo "[orchestrate] ===== epoch $e/$EPOCHS ====="
    if [[ "$e" -eq 1 ]]; then
      INITIAL_EPOCH="$e" MAX_TRAIN_EPOCHS="$e" SNAPSHOT_EPOCH_CKPT=1 SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 \
        bash "$PROJECT_DIR/scripts/train_anima_lora.sh"
    else
      if [[ ! -d "$STATE_DIR" ]]; then
        echo "[orchestrate] missing resume state: $STATE_DIR" >&2
        exit 4
      fi
      # Pass --initial_epoch explicitly: sd-scripts' train_state.json step is not
      # cumulative across separate invocations, but --resume restores optimizer,
      # scheduler, RNG and sampler state, and --initial_epoch selects epoch e.
      RESUME="$STATE_DIR" INITIAL_EPOCH="$e" MAX_TRAIN_EPOCHS="$e" SNAPSHOT_EPOCH_CKPT=1 SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 \
        bash "$PROJECT_DIR/scripts/train_anima_lora.sh"
    fi
    if [[ ! -f "$ckpt" && -f "$OUTPUT_DIR/${OUTPUT_NAME}.safetensors" ]]; then
      cp -f -- "$OUTPUT_DIR/${OUTPUT_NAME}.safetensors" "$ckpt"
    fi
    if [[ ! -f "$ckpt" ]]; then
      echo "[orchestrate] expected checkpoint not found: $ckpt" >&2
      exit 5
    fi
    echo "[orchestrate] generating weight sweep for $(basename "$ckpt")"
    bash "$PROJECT_DIR/scripts/generate_weight_sweep.sh" "$epoch_dir/weights" "$ckpt"
    REF_WEIGHT="${REFERENCE_LORA_MULTIPLIER:-1.0}"
    REF_LABEL="$(printf '%.2f' "$REF_WEIGHT")"
    echo "[orchestrate] generating full-prompt reference samples (weight=$REF_LABEL)"
    bash "$PROJECT_DIR/scripts/generate_anima_samples.sh" "$epoch_dir/full_w_${REF_LABEL}" "$ckpt" "$REF_WEIGHT"
    sync || true
  done
fi

if command -v python >/dev/null 2>&1; then
  python "$PROJECT_DIR/scripts/make_weight_grid.py" "$SAMPLES_ROOT" || true
  python "$PROJECT_DIR/scripts/make_epoch_grid.py" "$SAMPLES_ROOT" || true
  CHECK_ARGS=(
    "$SAMPLES_ROOT"
    --prompts "$PROJECT_DIR/configs/eval_prompts.txt"
    --sweep-prompts "$PROJECT_DIR/configs/eval_weight_prompts.txt"
    --weights "$WEIGHT_SWEEP"
    --epochs "$EPOCHS"
    --reference-weight "${REFERENCE_LORA_MULTIPLIER:-1.0}"
  )
  if [[ "${SKIP_BASELINE:-0}" == "1" ]]; then
    CHECK_ARGS+=(--skip-baseline)
  fi
  python "$PROJECT_DIR/scripts/check_sweep_cartesian.py" "${CHECK_ARGS[@]}"
fi
echo "[orchestrate] done. samples: $SAMPLES_ROOT"