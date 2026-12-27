#!/usr/bin/env bash
# Sweep LoRA multipliers for one checkpoint using the full Cartesian prompt table.
# Resume-safe: complete weight dirs are skipped; partial/stale dirs are cleaned and regenerated.
# Usage:
#   bash scripts/generate_weight_sweep.sh <out_dir> <lora_weight> [weights...]
# Examples:
#   bash scripts/generate_weight_sweep.sh outputs/samples/epoch_01/weights outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-000001.safetensors
#   bash scripts/generate_weight_sweep.sh outputs/samples/epoch_01/weights <ckpt> 0.2 0.4 0.6 0.8 1.0 1.2
# Environment:
#   WEIGHT_SWEEP="0.2 0.4 0.6 0.8 1.0 1.2"  (used when weights are not passed on the CLI)
#   WEIGHT_SWEEP_PROMPTS="<path>"            (default: configs/eval_prompts.txt, full Cartesian prompt table)
#   WEIGHT_SWEEP_SKIP_EXISTING=1             (default 1: skip complete weight dirs; 0: force clean+regen)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/configs/train.env"

OUT_DIR="${1:?usage: generate_weight_sweep.sh <out_dir> <lora_weight> [weights...]}"
LORA_WEIGHT="${2:?usage: generate_weight_sweep.sh <out_dir> <lora_weight> [weights...]}"
shift 2

if [[ "$#" -gt 0 ]]; then
  WEIGHTS="$*"
else
  WEIGHTS="${WEIGHT_SWEEP:-0.2 0.4 0.6 0.8 1.0 1.2}"
fi
WEIGHTS="${WEIGHTS//,/ }"
read -r -a WEIGHT_ARR <<< "$WEIGHTS"
if [[ "${#WEIGHT_ARR[@]}" -eq 0 ]]; then
  echo "[weight-sweep] ERROR: weight list is empty" >&2
  exit 2
fi
PROMPTS_FILE="${WEIGHT_SWEEP_PROMPTS:-$PROJECT_DIR/configs/eval_prompts.txt}"
CHECK_DIR="$PROJECT_DIR/scripts/check_dir_complete.py"
PYTHON_BIN="${PYTHON_BIN:-python}"
SKIP_EXISTING="${WEIGHT_SWEEP_SKIP_EXISTING:-1}"

if [[ ! -f "$LORA_WEIGHT" ]]; then
  echo "[weight-sweep] missing LoRA checkpoint: $LORA_WEIGHT" >&2
  exit 2
fi
if [[ ! -f "$PROMPTS_FILE" ]]; then
  echo "[weight-sweep] missing prompts file: $PROMPTS_FILE" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
printf '%s\n' "${WEIGHT_ARR[@]}" > "$OUT_DIR/weights_requested.txt"

for w in "${WEIGHT_ARR[@]}"; do
  norm="$(LC_ALL=C printf '%.2f' "$w")"
  wdir="$OUT_DIR/w_${norm}"

  if [[ -d "$wdir" ]] && "$PYTHON_BIN" "$CHECK_DIR" "$wdir" --prompts "$PROMPTS_FILE" --quiet; then
    if [[ "$SKIP_EXISTING" == "1" ]]; then
      echo "[weight-sweep] resume: skip complete weight=$norm dir=$wdir"
      continue
    fi
  fi
  if [[ -d "$wdir" ]]; then
    echo "[weight-sweep] resume: cleaning incomplete/stale weight=$norm dir=$wdir"
    rm -rf -- "$wdir"
  fi
  mkdir -p "$wdir"

  echo "[weight-sweep] generating weight=$norm dir=$wdir prompts=$PROMPTS_FILE"
  EVAL_PROMPTS="$PROMPTS_FILE" \
    bash "$PROJECT_DIR/scripts/generate_anima_samples.sh" "$wdir" "$LORA_WEIGHT" "$w"

  if ! "$PYTHON_BIN" "$CHECK_DIR" "$wdir" --prompts "$PROMPTS_FILE" --quiet; then
    echo "[weight-sweep] ERROR: generated weight dir is incomplete: $wdir" >&2
    "$PYTHON_BIN" "$CHECK_DIR" "$wdir" --prompts "$PROMPTS_FILE" || true
    exit 1
  fi
done

echo "[weight-sweep] done. weights: $WEIGHTS -> $OUT_DIR"