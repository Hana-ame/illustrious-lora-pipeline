#!/usr/bin/env bash
# 5-seed base-vs-LoRA comparison set: 12 prompts x 5 seeds = 60 images each.
#   1) original base model (NO LoRA, no trigger token) -> epoch_00_baseline_5seed/ (60 images)
#   2) epoch LoRA at a fixed multiplier                -> epoch_XX_lora_wW.WW_5seed/ (60 images)
# Written OUTSIDE samples/ so it never collides with the 6-weight Cartesian sweep
# (check_sweep_cartesian.py treats extra epoch_* dirs under samples/ as unexpected).
#
# Usage:
#   bash scripts/run_5seed_eval.sh [epoch=1] [lora_multiplier=1.0]
#   RANK=32 bash scripts/run_5seed_eval.sh 1 1.0
# Env: RANK (default 32), PROMPTS_FILE, BASE_PROMPTS_FILE, OUTPUT_ROOT (override for tests)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/configs/train.env"

if [[ -d /root/miniconda3/bin ]]; then
  export PATH="/root/miniconda3/bin:$PATH"
fi

EPOCH="${1:-1}"
W="${2:-1.0}"
RANK="${RANK:-32}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECK_DIR="$PROJECT_DIR/scripts/check_dir_complete.py"
CKPT="$PROJECT_DIR/outputs/rank_sweep/rank_${RANK}/lora/$(printf '%s_r%s-%06d.safetensors' "$OUTPUT_NAME" "$RANK" "$EPOCH")"
OUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/outputs/rank_sweep/rank_${RANK}/eval_5seed}"
BASE_OUT="$OUT_ROOT/epoch_00_baseline_5seed"
LORA_OUT="$(printf '%s/epoch_%02d_lora_w%.2f_5seed' "$OUT_ROOT" "$EPOCH" "$W")"
PROMPTS_FILE="${PROMPTS_FILE:-$PROJECT_DIR/configs/eval_prompts_5seed.txt}"
BASE_PROMPTS_FILE="${BASE_PROMPTS_FILE:-$PROJECT_DIR/configs/eval_baseline_prompts_5seed.txt}"

for f in "$CKPT" "$PROMPTS_FILE" "$BASE_PROMPTS_FILE"; do
  [[ -f "$f" ]] || { echo "[5seed] missing: $f" >&2; exit 2; }
done

# Generate one 60-image dir unless it is already complete (validated by check_dir_complete.py).
# Never deletes anything: a non-empty incomplete dir is reported and left untouched.
gen_dir() {
  local out="$1" prompts="$2"
  shift 2
  if "$PYTHON_BIN" "$CHECK_DIR" "$out" --prompts "$prompts" --quiet >/dev/null 2>&1; then
    echo "[5seed] complete, skip: $out"
    return 0
  fi
  if [[ -d "$out" ]] && [[ -n "$(ls -A "$out" 2>/dev/null)" ]]; then
    echo "[5seed] ERROR: non-empty incomplete dir, refusing to touch: $out" >&2
    return 1
  fi
  mkdir -p "$out"
  echo "[5seed] $(date '+%F %T') generating -> $out"
  EVAL_PROMPTS="$prompts" bash "$PROJECT_DIR/scripts/generate_anima_samples.sh" "$out" "$@"
  "$PYTHON_BIN" "$CHECK_DIR" "$out" --prompts "$prompts"
  echo "[5seed] $(date '+%F %T') done: $out"
}

echo "[5seed] epoch=$EPOCH weight=$W checkpoint=$CKPT"
gen_dir "$BASE_OUT" "$BASE_PROMPTS_FILE"
gen_dir "$LORA_OUT" "$PROMPTS_FILE" "$CKPT" "$W"
echo "[5seed] all done $(date '+%F %T')"