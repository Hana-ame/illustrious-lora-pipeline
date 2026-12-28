#!/usr/bin/env bash
# ==============================================================================
# 03_build_cache.sh
# 单独一次性为数据集全部图片生成 latent + TE 磁盘 .npz 缓存
# 独立于训练之外，避免训练起步掉到 30% GPU 利用率
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

FORCE_FLAG=""
if [[ "${1:-}" == "--force" ]]; then
  FORCE_FLAG="--force"
fi

# 1. 先做 Preflight 兜底校验
bash "${SCRIPT_DIR}/02_preflight_check.sh"

# 2. 检查是否已有全部 .npz 缓存（幂等跳过）
EXPECTED_NPZ="$((EXPECTED_TOTAL_COUNT * 2))"
count_npz() {
  find "${DATA_MAIN_DIR}" -maxdepth 1 -type f -name "*.npz" | wc -l | tr -d ' '
}

CUR_NPZ="$(count_npz)"
if [[ -z "${FORCE_FLAG}" && "${CUR_NPZ}" -ge "${EXPECTED_NPZ}" ]]; then
  log_info "磁盘 .npz 缓存已齐备 (${CUR_NPZ}/${EXPECTED_NPZ})，跳过重建（加 --force 可强制重算）"
  exit 0
fi

# 3. 拿全局 GPU 锁后构建缓存
acquire_gpu_lock

log_info "=== [03] 开始构建 ${EXPECTED_TOTAL_COUNT} 张图的 Latent + TE 磁盘 .npz 缓存 ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_anima_cache.py" \
  --sd_scripts_dir "${SD_SCRIPTS_DIR}" \
  --dataset_config "${DATASET_TOML}" \
  --vae "${VAE_MODEL}" \
  --qwen3 "${TE_MODEL}" \
  --vae_batch_size 4 \
  --te_batch_size 8 \
  --qwen_image_vae_2d \
  ${FORCE_FLAG}

FINAL_NPZ="$(count_npz)"
log_info "磁盘 .npz 缓存统计: ${FINAL_NPZ} / 期望 ${EXPECTED_NPZ}"
if [[ "${FINAL_NPZ}" -lt "${EXPECTED_NPZ}" ]]; then
  log_error "缓存文件数量不足 (${FINAL_NPZ} < ${EXPECTED_NPZ})，请检查日志！"
  exit 1
fi

log_info "=== [03] 磁盘缓存构建完成 ==="
