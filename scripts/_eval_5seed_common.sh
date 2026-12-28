#!/usr/bin/env bash
# 独立多-seed 评测公共逻辑：直接复用同一份 eval_prompts.txt / eval_baseline_prompts.txt，
# 运行期按 EVAL_5SEED_COUNT 展开多 seed（默认 16x5 = 80 组 base vs LoRA，带全局 GPU flock 锁）
set -euo pipefail

RANK="$1"
TARGET_EPOCH="${2:-${MAX_TRAIN_EPOCHS:-10}}"
TARGET_WEIGHT="${3:-1.0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

acquire_gpu_lock

LORA_DIR="${OUTPUTS_ROOT}/rank_${RANK}/lora"
OUT_5SEED_DIR="${OUTPUTS_ROOT}/rank_${RANK}/eval_5seed"
mkdir -p "${OUT_5SEED_DIR}"

log_info "=== [07] 启动 Rank ${RANK} 多-seed 评测 (epoch=${TARGET_EPOCH}, weight=${TARGET_WEIGHT}, seeds_per_prompt=${EVAL_5SEED_COUNT:-5}) ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/resident_eval.py" \
  --mode 5seed \
  --sd_scripts_dir "${SD_SCRIPTS_DIR}" \
  --dit "${DIT_MODEL}" \
  --text_encoder "${TE_MODEL}" \
  --vae "${VAE_MODEL}" \
  --attn_mode "${ATTN_MODE}" \
  --lora_dir "${LORA_DIR}" \
  --lora_prefix "${LORA_PREFIX}_r${RANK}" \
  --output_dir "${OUT_5SEED_DIR}" \
  --eval_prompts "${EVAL_PROMPTS_FILE}" \
  --baseline_prompts "${EVAL_BASELINE_PROMPTS_FILE}" \
  --seeds_per_prompt "${EVAL_5SEED_COUNT:-5}" \
  --seed_base "${EVAL_5SEED_BASE:-3100}" \
  --target_epoch "${TARGET_EPOCH}" \
  --target_weight "${TARGET_WEIGHT}" \
  --infer_batch_size "${EVAL_INFER_BATCH_SIZE}" \
  --infer_steps "${EVAL_INFER_STEPS}" \
  --guidance_scale "${EVAL_GUIDANCE_SCALE}" \
  --flow_shift "${EVAL_FLOW_SHIFT}" \
  --height "${EVAL_HEIGHT}" \
  --width "${EVAL_WIDTH}" \
  --negative_prompt "${EVAL_NEGATIVE_PROMPT}" \
  --lora_apply_mode "${EVAL_LORA_APPLY_MODE}"

log_info "=== [07] Rank ${RANK} 多-seed 评测完成: ${OUT_5SEED_DIR} ==="
