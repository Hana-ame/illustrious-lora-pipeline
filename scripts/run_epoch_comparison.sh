#!/usr/bin/env bash
# Baseline + one-epoch-at-a-time training + fixed-prompt sample generation.
# Intended to run on the rented GPU machine from the project root:
#   bash scripts/run_epoch_comparison.sh
# Outputs:
#   outputs/samples/epoch_00_baseline
#   outputs/samples/epoch_01 ... epoch_05
#   outputs/samples/epoch_00-05_compare.jpg
# Environment:
#   EPOCHS=5 (default), SKIP_BASELINE=0, SKIP_TRAIN=0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/configs/train.env"

EPOCHS="${EPOCHS:-5}"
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
      MAX_TRAIN_EPOCHS=1 SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 \
        bash "$PROJECT_DIR/scripts/train_anima_lora.sh"
    else
      if [[ ! -d "$STATE_DIR" ]]; then
        echo "[orchestrate] missing resume state: $STATE_DIR" >&2
        exit 4
      fi
      RESUME="$STATE_DIR" MAX_TRAIN_EPOCHS="$e" SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 \
        bash "$PROJECT_DIR/scripts/train_anima_lora.sh"
    fi
    if [[ ! -f "$ckpt" ]]; then
      echo "[orchestrate] expected checkpoint not found: $ckpt" >&2
      exit 5
    fi
    echo "[orchestrate] generating samples from $(basename "$ckpt")"
    bash "$PROJECT_DIR/scripts/generate_anima_samples.sh" "$epoch_dir" "$ckpt"
    sync || true
  done
fi

if command -v python >/dev/null 2>&1; then
  python "$PROJECT_DIR/scripts/make_epoch_grid.py" "$SAMPLES_ROOT" || true
fi
echo "[orchestrate] done. samples: $SAMPLES_ROOT"