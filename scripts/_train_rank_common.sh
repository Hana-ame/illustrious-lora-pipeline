#!/usr/bin/env bash
# ==============================================================================
# 阶段 A：训练常驻公共逻辑（由 04_train_rank32.sh / 04_train_rank64.sh 调用）
# 单进程一次训满 20 epoch；只在 epoch 10（810 步）与 epoch 20（1620 步）保存 LoRA，
# 不保存中间过程（无中间 epoch 权重、无 -state 断点目录）
# ==============================================================================
set -euo pipefail

RANK="$1"
ALPHA="$2"
shift 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

EXPECTED_EPOCHS_STR="${CHECKPOINT_EPOCHS:-10 20}"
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

validate_and_clean_lora() {
  local ep ep_file missing=0 f bn expected_bn keep
  for ep in ${EXPECTED_EPOCHS_STR}; do
    ep_file="${OUT_LORA_DIR}/${OUTPUT_NAME}-$(printf '%06d' "${ep}").safetensors"
    if [[ ! -f "${ep_file}" ]]; then
      log_error "缺少目标 checkpoint 权重: ${ep_file}"
      missing=$((missing + 1))
    fi
  done
  if [[ "${missing}" -gt 0 ]]; then
    log_error "Rank ${RANK} 目标 LoRA 不完整（缺失 ${missing} 份）！"
    return 1
  fi
  # 清理非目标中间 LoRA，保证目录里只留目标两份
  for f in "${OUT_LORA_DIR}"/*.safetensors; do
    [[ -f "${f}" ]] || continue
    bn="$(basename "${f}")"
    keep=0
    for ep in ${EXPECTED_EPOCHS_STR}; do
      expected_bn="${OUTPUT_NAME}-$(printf '%06d' "${ep}").safetensors"
      [[ "${bn}" == "${expected_bn}" ]] && keep=1
    done
    if [[ "${keep}" -eq 0 ]]; then
      log_warn "清理非目标中间 LoRA: ${f}"
      rm -f "${f}"
    fi
  done
  # 清理历史残留的优化器断点目录（本版本不再保存 state）
  find "${OUT_LORA_DIR}" -maxdepth 1 -type d -name "${OUTPUT_NAME}-*-state" -exec rm -rf {} + 2>/dev/null || true
  log_info "目标 LoRA 校验通过，仅保留 epoch: ${EXPECTED_EPOCHS_STR}"
}

if [[ -f "${FINAL_LORA}" ]]; then
  log_info "Rank ${RANK} 最终 epoch LoRA 已存在 (${FINAL_LORA})，跳过训练。如需重训请先移走旧文件。"
  validate_and_clean_lora
  exit 0
fi

# 4. 可选部分 gradient checkpointing 提速与 warmup 参数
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

# 7. 校验目标 checkpoint 是否齐全，并清理非目标中间过程
validate_and_clean_lora

log_info "=== [04] Rank ${RANK} 训练完成，仅保留 epoch ${EXPECTED_EPOCHS_STR} 两份目标 LoRA ==="
