#!/usr/bin/env bash
# ==============================================================================
# 阶段 A：训练常驻公共逻辑（由 04_train_rank32.sh / 04_train_rank64.sh 调用）
# 单进程一次训满 10 epoch，保留 -000001..-000010 全部 10 份 BF16 LoRA，支持断点续训
# ==============================================================================
set -euo pipefail

RANK="$1"
ALPHA="$2"
shift 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

AUTO_RESUME="${AUTO_RESUME:-1}"
EXTRA_ARGS=("$@")

# 1. Preflight 强校验兜底
bash "${SCRIPT_DIR}/02_preflight_check.sh"

# 2. 检查磁盘缓存是否就绪
EXPECTED_NPZ="$((EXPECTED_TOTAL_COUNT * 2))"
NPZ_MAIN=0
if [[ "${EXPECTED_MAIN_COUNT}" -gt 0 ]]; then
  NPZ_MAIN="$(find "${DATA_MAIN_DIR}" -maxdepth 1 -type f -name "*.npz" | wc -l | tr -d ' ')"
fi
NPZ_SUPP="$(find "${DATA_SUPP_DIR}" -maxdepth 1 -type f -name "*.npz" | wc -l | tr -d ' ')"
if [[ "$((NPZ_MAIN + NPZ_SUPP))" -lt "${EXPECTED_NPZ}" ]]; then
  log_warn "检测到磁盘 .npz 缓存不完整 ($((NPZ_MAIN + NPZ_SUPP))/${EXPECTED_NPZ})，自动先运行 03_build_cache.sh"
  bash "${SCRIPT_DIR}/03_build_cache.sh"
fi

# 3. 拿全局 GPU 锁
acquire_gpu_lock

OUT_LORA_DIR="${OUTPUTS_ROOT}/rank_${RANK}/lora"
LOG_DIR="${OUTPUTS_ROOT}/rank_${RANK}/logs"
mkdir -p "${OUT_LORA_DIR}" "${LOG_DIR}"

OUTPUT_NAME="${LORA_PREFIX}_r${RANK}"
FINAL_EPOCH_TAG="$(printf '%06d' "${MAX_TRAIN_EPOCHS}")"
FINAL_LORA="${OUT_LORA_DIR}/${OUTPUT_NAME}-${FINAL_EPOCH_TAG}.safetensors"

if [[ -f "${FINAL_LORA}" ]]; then
  log_info "Rank ${RANK} 最终 epoch LoRA 已存在 (${FINAL_LORA})，跳过训练。如需重训请先移走旧文件。"
  exit 0
fi

# 4. 检测是否需要从 -state 断点续训
RESUME_ARGS=()
if [[ "${AUTO_RESUME}" == "1" ]]; then
  LATEST_STATE="$(find "${OUT_LORA_DIR}" -maxdepth 1 -type d -name "${OUTPUT_NAME}-*-state" | sort | tail -n 1 || true)"
  if [[ -n "${LATEST_STATE}" && -d "${LATEST_STATE}" ]]; then
    log_info "检测到训练断点，自动续训: ${LATEST_STATE}"
    RESUME_ARGS=(--resume "${LATEST_STATE}")
  fi
fi

# 5. 可选部分 gradient checkpointing 提速与 warmup 参数
GC_SKIP_ARGS=()
if [[ "${GRADIENT_CHECKPOINTING_SKIP_BLOCKS:-0}" -gt 0 ]]; then
  GC_SKIP_ARGS=(--gradient_checkpointing_skip_blocks "${GRADIENT_CHECKPOINTING_SKIP_BLOCKS}")
fi

WARMUP_ARGS=()
if [[ -n "${LR_WARMUP_RATIO:-}" && "${LR_WARMUP_RATIO}" != "0" ]]; then
  WARMUP_ARGS=(--lr_warmup_steps "${LR_WARMUP_RATIO}")
fi

log_info "=== [04] 启动 Rank ${RANK} (alpha=${ALPHA}) 单进程常驻训练 (${MAX_TRAIN_EPOCHS} epochs) ==="
log_info "LR=${LEARNING_RATE} | Scheduler=${LR_SCHEDULER} | BS=${TRAIN_BATCH_SIZE} x GradAccum=${GRADIENT_ACCUMULATION_STEPS:-1} | Save=${SAVE_PRECISION:-bf16}"
log_info "输出目录: ${OUT_LORA_DIR}"

"${ACCELERATE_BIN}" launch \
  --num_cpu_threads_per_process 2 \
  "${SD_SCRIPTS_DIR}/anima_train_network.py" \
  --pretrained_model_name_or_path="${DIT_MODEL}" \
  --qwen3="${TE_MODEL}" \
  --vae="${VAE_MODEL}" \
  --dataset_config="${DATASET_TOML}" \
  --output_dir="${OUT_LORA_DIR}" \
  --output_name="${OUTPUT_NAME}" \
  --save_model_as="safetensors" \
  --save_precision="${SAVE_PRECISION:-bf16}" \
  --network_module="networks.lora_anima" \
  --network_dim="${RANK}" \
  --network_alpha="${ALPHA}" \
  --network_train_unet_only \
  --learning_rate="${LEARNING_RATE}" \
  --optimizer_type="${OPTIMIZER_TYPE}" \
  --lr_scheduler="${LR_SCHEDULER}" \
  ${WARMUP_ARGS[@]+"${WARMUP_ARGS[@]}"} \
  --gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS:-2}" \
  --timestep_sampling="${TIMESTEP_SAMPLING}" \
  --discrete_flow_shift="${DISCRETE_FLOW_SHIFT}" \
  --max_train_epochs="${MAX_TRAIN_EPOCHS}" \
  --save_every_n_epochs="${SAVE_EVERY_N_EPOCHS}" \
  --save_state \
  --mixed_precision="${MIXED_PRECISION}" \
  --attn_mode="${ATTN_MODE}" \
  --gradient_checkpointing \
  ${GC_SKIP_ARGS[@]+"${GC_SKIP_ARGS[@]}"} \
  --cache_latents \
  --cache_latents_to_disk \
  --cache_text_encoder_outputs \
  --cache_text_encoder_outputs_to_disk \
  --qwen_image_vae_2d \
  --max_data_loader_n_workers="${DATA_LOADER_WORKERS}" \
  --persistent_data_loader_workers \
  --seed="${TRAIN_SEED}" \
  --logging_dir="${LOG_DIR}" \
  --log_prefix="rank_${RANK}_" \
  ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

# 6. 统一最后一轮编号命名（mv 替代 cp，避免 08 步把第 10 轮归档两遍）
UNNUMBERED_FINAL="${OUT_LORA_DIR}/${OUTPUT_NAME}.safetensors"
if [[ -f "${UNNUMBERED_FINAL}" ]]; then
  if [[ ! -f "${FINAL_LORA}" ]]; then
    log_info "重命名最终轮权重为统一编号文件: ${FINAL_LORA}"
    mv -f "${UNNUMBERED_FINAL}" "${FINAL_LORA}"
  else
    rm -f "${UNNUMBERED_FINAL}"
  fi
fi

# 7. 校验 10 份独立编号 LoRA 全部留档
MISSING=0
for ep in $(seq 1 "${MAX_TRAIN_EPOCHS}"); do
  ep_file="${OUT_LORA_DIR}/${OUTPUT_NAME}-$(printf '%06d' "${ep}").safetensors"
  if [[ ! -f "${ep_file}" ]]; then
    log_error "缺少 epoch ${ep} 权重文件: ${ep_file}"
    MISSING=$((MISSING + 1))
  fi
done

if [[ "${MISSING}" -gt 0 ]]; then
  log_error "Rank ${RANK} 权重留档不完整（缺失 ${MISSING} 份）！"
  exit 1
fi

log_info "=== [04] Rank ${RANK} 训练完成，全部 ${MAX_TRAIN_EPOCHS} 份独立编号 LoRA 已留档 ==="
