#!/usr/bin/env bash
# Sweep LoRA multipliers for one checkpoint using a fixed prompt subset.
# Usage:
#   bash scripts/generate_weight_sweep.sh <out_dir> <lora_weight> [weights...]
# Examples:
#   bash scripts/generate_weight_sweep.sh outputs/samples/epoch_01/weights outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-000001.safetensors
#   bash scripts/generate_weight_sweep.sh outputs/samples/epoch_01/weights <ckpt> 0.2 0.4 0.6 0.8 1.0 1.2
# Environment:
#   WEIGHT_SWEEP="0.2 0.4 0.6 0.8 1.0 1.2"  (used when weights are not passed on the CLI)
#   WEIGHT_SWEEP_PROMPTS="<path>"            (default: configs/eval_prompts.txt, full Cartesian prompt table)
#   WEIGHT_SWEEP_SKIP_EXISTING=1             (skip weight dirs that already contain PNGs)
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
PROMPTS_FILE="${WEIGHT_SWEEP_PROMPTS:-$PROJECT_DIR/configs/eval_prompts.txt}"

if [[ ! -f "$LORA_WEIGHT" ]]; then
  echo "[weight-sweep] missing LoRA checkpoint: $LORA_WEIGHT" >&2
  exit 2
fi
if [[ ! -f "$PROMPTS_FILE" ]]; then
  echo "[weight-sweep] missing prompts file: $PROMPTS_FILE" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
printf '%s\n' $WEIGHTS > "$OUT_DIR/weights_requested.txt"

for w in $WEIGHTS; do
  norm="$(printf '%.2f' "$w")"
  wdir="$OUT_DIR/w_${norm}"
  if [[ "${WEIGHT_SWEEP_SKIP_EXISTING:-0}" == "1" ]] && compgen -G "$wdir/*.png" >/dev/null; then
    echo "[weight-sweep] skip existing weight=$norm dir=$wdir"
    continue
  fi
  echo "[weight-sweep] generating weight=$norm dir=$wdir prompts=$PROMPTS_FILE"
  EVAL_PROMPTS="$PROMPTS_FILE" \
    bash "$PROJECT_DIR/scripts/generate_anima_samples.sh" "$wdir" "$LORA_WEIGHT" "$w"
done

echo "[weight-sweep] done. weights: $WEIGHTS -> $OUT_DIR"