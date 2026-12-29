#!/usr/bin/env bash
# ==============================================================================
# 05_eval_fast_rank32.sh
# V3 快速科学验图（4 条精选 prompt：2 条白底粉彩同域 + 2 条暗夜/室内跨域）
# 跑同 prompt w=0.0 净底模对照 + ep 10/20 @ w=1.0（对应 810/1620 优化步，共 12 张图，~2 分钟）
# 跑完自动生成快验总览拼图到 outputs/rank_32/samples_fast/grids/
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

acquire_gpu_lock

LORA_DIR="${OUTPUTS_ROOT}/rank_32/lora"
FAST_DIR="${OUTPUTS_ROOT}/rank_32/samples_fast"
mkdir -p "${FAST_DIR}"
CHECKPOINT_EPOCHS="${CHECKPOINT_EPOCHS:-10 20}"
# shellcheck disable=SC2206
CHECKPOINT_ARR=(${CHECKPOINT_EPOCHS})

log_info "=== [05-fast] 启动 Rank 32 快速验图 (same-prompt w=0.0 + ep ${CHECKPOINT_EPOCHS} @ w=1.0) ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/resident_eval.py"   --mode grid   --sd_scripts_dir "${SD_SCRIPTS_DIR}"   --dit "${DIT_MODEL}"   --text_encoder "${TE_MODEL}"   --vae "${VAE_MODEL}"   --attn_mode "${ATTN_MODE}"   --lora_dir "${LORA_DIR}"   --lora_prefix "${LORA_PREFIX}_r32"   --output_dir "${FAST_DIR}"   --eval_prompts "${EVAL_FAST_PROMPTS_FILE}"   --skip_baseline   --also_trigger_base   --epochs ${CHECKPOINT_ARR[*]}   --weights 1.0   --infer_batch_size "${EVAL_INFER_BATCH_SIZE}"   --infer_steps "${EVAL_INFER_STEPS}"   --guidance_scale "${EVAL_GUIDANCE_SCALE}"   --flow_shift "${EVAL_FLOW_SHIFT}"   --height "${EVAL_HEIGHT}"   --width "${EVAL_WIDTH}"   --negative_prompt "${EVAL_NEGATIVE_PROMPT}"   --lora_apply_mode "${EVAL_LORA_APPLY_MODE}"

# 复用 epoch_00_trigger_base 作为拼图基线列（无软链，真副本）
if [[ -d "${FAST_DIR}/epoch_00_trigger_base" && ! -d "${FAST_DIR}/epoch_00_baseline" ]]; then
  cp -a "${FAST_DIR}/epoch_00_trigger_base" "${FAST_DIR}/epoch_00_baseline"
fi

"${PYTHON_BIN}" "${SCRIPT_DIR}/build_grids.py"   --samples_dir "${FAST_DIR}"   --weights 1.0   --overview_weight 1.0   --max_epochs "${MAX_TRAIN_EPOCHS}"   --force

log_info "=== [05-fast] 快速验图完成，请查看: ${FAST_DIR}/grids/overview_all_epochs_w1.0.jpg ==="
