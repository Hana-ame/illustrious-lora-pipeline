#!/usr/bin/env bash
# 03_build_cache.sh — 一次性在 /root/autodl-tmp 内构建 Latent + TE 磁盘 .npz 缓存
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

FORCE_FLAG=""
if [[ "${1:-}" == "--force" ]]; then FORCE_FLAG="--force"; fi

bash "${SCRIPT_DIR}/02_preflight_check.sh"

IMG_COUNT="$(count_images "${DATA_DIR}")"
EXPECTED_NPZ="$((IMG_COUNT * 2))"
CUR_NPZ="$(find "${DATA_DIR}" -maxdepth 1 -type f -name "*.npz" | wc -l | tr -d ' ')"

if [[ -z "${FORCE_FLAG}" && "${CUR_NPZ}" -ge "${EXPECTED_NPZ}" && "${EXPECTED_NPZ}" -gt 0 ]]; then
  log_info "磁盘 .npz 缓存已齐备 (${CUR_NPZ}/${EXPECTED_NPZ})，跳过重建（加 --force 强制重算）"
  exit 0
fi

acquire_gpu_lock
log_info "=== [03] 开始构建 ${IMG_COUNT} 张图的磁盘 .npz 缓存 ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_anima_cache.py" \
  --sd_scripts_dir "${SD_SCRIPTS_DIR}" \
  --dataset_config "${DATASET_TOML}" \
  --vae "${VAE_MODEL}" \
  --qwen3 "${TE_MODEL}" \
  --vae_batch_size 4 \
  --te_batch_size 8 \
  --qwen_image_vae_2d \
  ${FORCE_FLAG}

FINAL_NPZ="$(find "${DATA_DIR}" -maxdepth 1 -type f -name "*.npz" | wc -l | tr -d ' ')"
if [[ "${FINAL_NPZ}" -lt "${EXPECTED_NPZ}" ]]; then
  log_error "缓存文件数量不足 (${FINAL_NPZ} < ${EXPECTED_NPZ})"
  exit 1
fi
log_info "=== [03] 磁盘缓存构建完成 (${FINAL_NPZ}/${EXPECTED_NPZ}) ==="
