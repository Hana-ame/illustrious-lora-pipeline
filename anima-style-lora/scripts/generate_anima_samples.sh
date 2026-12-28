#!/usr/bin/env bash
# Generate fixed-prompt Anima sample images for one checkpoint.
# Usage:
#   bash scripts/generate_anima_samples.sh <out_dir> [lora_weight] [lora_multiplier]
# lora_multiplier defaults to 1.0; override with the 3rd argument or LORA_MULTIPLIER.
# If lora_weight is omitted, generate with base Anima (epoch 00 baseline).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/configs/train.env"

OUT_DIR="${1:?usage: generate_anima_samples.sh <out_dir> [lora_weight] [lora_multiplier]}"
LORA_WEIGHT="${2:-}"
LORA_MULTIPLIER="${3:-${LORA_MULTIPLIER:-1.0}}"
PROMPTS_FILE="${EVAL_PROMPTS:-$PROJECT_DIR/configs/eval_prompts.txt}"
SD_SCRIPTS_DIR="${SD_SCRIPTS_DIR:-$PROJECT_DIR/vendor/sd-scripts}"
INFER_SCRIPT="$SD_SCRIPTS_DIR/anima_minimal_inference.py"
PYTHON_BIN="${PYTHON_BIN:-python}"

for f in "$INFER_SCRIPT" "$BASE_MODEL" "$QWEN3" "$VAE" "$PROMPTS_FILE"; do
  if [[ ! -f "$f" ]]; then echo "[samples] missing: $f" >&2; exit 2; fi
done
if [[ -n "$LORA_WEIGHT" && ! -f "$LORA_WEIGHT" ]]; then
  echo "[samples] missing LoRA: $LORA_WEIGHT" >&2; exit 2
fi

mkdir -p "$OUT_DIR"
ARGS=(
  --dit "$BASE_MODEL"
  --vae "$VAE"
  --text_encoder "$QWEN3"
  --qwen_image_vae_2d
  --vae_chunk_size 64
  --vae_disable_cache
  --from_file "$PROMPTS_FILE"
  --save_path "$OUT_DIR"
  --image_size 1216 832
  --infer_steps 30
  --guidance_scale 4.5
  --flow_shift 5.0
  --negative_prompt "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration, lowres, bad anatomy, bad hands, text, watermark, signature"
  --attn_mode "${ATTN_MODE:-torch}"
)
if [[ -n "$LORA_WEIGHT" ]]; then
  ARGS+=(--lora_weight "$LORA_WEIGHT" --lora_multiplier "$LORA_MULTIPLIER")
  echo "[samples] lora=$LORA_WEIGHT multiplier=$LORA_MULTIPLIER"
else
  echo "[samples] lora=NONE (base / epoch 00)"
fi
echo "[samples] output=$OUT_DIR"
"$PYTHON_BIN" "$INFER_SCRIPT" "${ARGS[@]}"