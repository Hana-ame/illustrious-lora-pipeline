#!/usr/bin/env bash
# 05_eval_resident_rank32.sh — Rank 32 单进程常驻「快验 + 全量」合并评测
#
# 同一个 resident_eval.py 进程内完成：
#   1) 4 条快验 prompt：同 prompt w=0 净底模对照 + ep10/20 @ w=1.0（samples_fast/，12 张）
#   2) 完整评测：12 条正式 prompt + 12 条基线 prompt × ep10/20 × w=0.8/1.0/1.2（samples/，84 张）
#   3) 5-seed 评测：60 组无触发词 Base + ep20 @ w=1.0 LoRA（eval_5seed/，120 张）
# 全程只加载一次 DiT/VAE 和一次文本嵌入（TE 编码完即释放），每个 epoch 的 LoRA 只 load_lora 一次；
# 不再拆成 05fast / 05 / 07 多个进程，避免阶段间重复冷启动。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

acquire_gpu_lock

LORA_DIR="${OUTPUTS_ROOT}/rank_32/lora"
SAMPLES_DIR="${OUTPUTS_ROOT}/rank_32/samples"
FAST_DIR="${OUTPUTS_ROOT}/rank_32/samples_fast"
mkdir -p "${SAMPLES_DIR}" "${FAST_DIR}"

# shellcheck disable=SC2206
WEIGHT_ARR=(${EVAL_WEIGHTS})
CHECKPOINT_EPOCHS="${CHECKPOINT_EPOCHS:-10 20}"
# shellcheck disable=SC2206
EPOCHS_SEQ=(${CHECKPOINT_EPOCHS})
FAST_WEIGHT="${EVAL_FAST_WEIGHT:-1.0}"
SEED5_EPOCH="${EVAL_5SEED_EPOCH:-${MAX_TRAIN_EPOCHS}}"
SEED5_WEIGHT="${EVAL_5SEED_WEIGHT:-1.0}"

log_info "=== [05] 启动 Rank 32 单进程常驻「快验 + 全量 + 5-seed」合并评测 (epochs [${CHECKPOINT_EPOCHS}] × 快验 w=${FAST_WEIGHT}, 全量 w=[${EVAL_WEIGHTS}], 5seed ep=${SEED5_EPOCH} w=${SEED5_WEIGHT}) ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/resident_eval.py" \
  --mode grid \
  --sd_scripts_dir "${SD_SCRIPTS_DIR}" \
  --dit "${DIT_MODEL}" \
  --text_encoder "${TE_MODEL}" \
  --vae "${VAE_MODEL}" \
  --attn_mode "${ATTN_MODE}" \
  --lora_dir "${LORA_DIR}" \
  --lora_prefix "${LORA_PREFIX}_r32" \
  --output_dir "${SAMPLES_DIR}" \
  --eval_prompts "${EVAL_PROMPTS_FILE}" \
  --baseline_prompts "${EVAL_BASELINE_PROMPTS_FILE}" \
  --fast_prompts "${EVAL_FAST_PROMPTS_FILE}" \
  --fast_output_dir "${FAST_DIR}" \
  --fast_weights "${FAST_WEIGHT}" \
  --seed5_prompts "${EVAL_5SEED_PROMPTS_FILE}" \
  --seed5_baseline_prompts "${EVAL_5SEED_BASELINE_PROMPTS_FILE}" \
  --seed5_output_dir "${OUTPUTS_ROOT}/rank_32/eval_5seed" \
  --seed5_epoch "${SEED5_EPOCH}" \
  --seed5_weight "${SEED5_WEIGHT}" \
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
  --also_trigger_base

# 快验拼图（CPU 侧拼图，不涉及 GPU 模型加载）
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_grids.py" \
  --samples_dir "${FAST_DIR}" \
  --weights "${FAST_WEIGHT}" \
  --overview_weight "${FAST_WEIGHT}" \
  --max_epochs "${MAX_TRAIN_EPOCHS}" \
  --force

log_info "=== [05] Rank 32 合并常驻评测完成: ${SAMPLES_DIR} + 快验 ${FAST_DIR} + 5seed ${OUTPUTS_ROOT}/rank_32/eval_5seed ==="
