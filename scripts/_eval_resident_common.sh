#!/usr/bin/env bash
# 阶段 B：常驻显存评测公共调用器（由 05_eval_resident_rank32.sh / 64.sh 调用）
set -euo pipefail

RANK="$1"
shift
EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

acquire_gpu_lock

LORA_DIR="${OUTPUTS_ROOT}/rank_${RANK}/lora"
SAMPLES_DIR="${OUTPUTS_ROOT}/rank_${RANK}/samples"
mkdir -p "${SAMPLES_DIR}"

# shellcheck disable=SC2206
WEIGHT_ARR=(${EVAL_WEIGHTS})
CHECKPOINT_EPOCHS="${CHECKPOINT_EPOCHS:-10 20}"
# shellcheck disable=SC2206
EPOCHS_SEQ=(${CHECKPOINT_EPOCHS})

log_info "=== [05] 启动 Rank ${RANK} 单进程常驻显存评测 (baseline + checkpoints [${CHECKPOINT_EPOCHS}] x [${EVAL_WEIGHTS}]) ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/resident_eval.py" \
  --mode grid \
  --sd_scripts_dir "${SD_SCRIPTS_DIR}" \
  --dit "${DIT_MODEL}" \
  --text_encoder "${TE_MODEL}" \
  --vae "${VAE_MODEL}" \
  --attn_mode "${ATTN_MODE}" \
  --lora_dir "${LORA_DIR}" \
  --lora_prefix "${LORA_PREFIX}_r${RANK}" \
  --output_dir "${SAMPLES_DIR}" \
  --eval_prompts "${EVAL_PROMPTS_FILE}" \
  --baseline_prompts "${EVAL_BASELINE_PROMPTS_FILE}" \
  --epochs "${EPOCHS_SEQ[@]}" \
  --weights "${WEIGHT_ARR[@]}" \
  --infer_batch_size "${EVAL_INFER_BATCH_SIZE}" \
  --infer_steps "${EVAL_INFER_STEPS}" \
  --guidance_scale "${EVAL_GUIDANCE_SCALE}" \
  --flow_shift "${EVAL_FLOW_SHIFT}" \
  --height "${EVAL_HEIGHT}" \
  --width "${EVAL_WIDTH}" \
  --negative_prompt "${EVAL_NEGATIVE_PROMPT}" \
  --lora_apply_mode "${EVAL_LORA_APPLY_MODE}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

log_info "=== [05] Rank ${RANK} 常驻评测完成 ==="
