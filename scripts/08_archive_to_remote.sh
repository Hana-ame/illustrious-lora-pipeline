#!/usr/bin/env bash
# ==============================================================================
# 08_archive_to_remote.sh
# 显式归档到 HuggingFace（可选）与 /root/autodl-fs，并逐文件校验字节大小。
# 用法: bash scripts/08_archive_to_remote.sh [rank:32|64] [--skip-hf] [--skip-remote-fs] [--shutdown]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

RANK="${1:-${DEFAULT_RANK:-32}}"
shift $(( $# > 0 ? 1 : 0 ))

SKIP_HF=0
SKIP_REMOTE_FS=0
AUTO_SHUTDOWN=0
for arg in "$@"; do
  case "${arg}" in
    --skip-hf) SKIP_HF=1 ;;
    --skip-remote-fs) SKIP_REMOTE_FS=1 ;;
    --shutdown) AUTO_SHUTDOWN=1 ;;
    *) echo "未知参数: ${arg}" >&2; exit 1 ;;
  esac
done

LOCAL_RANK_DIR="${OUTPUTS_ROOT}/rank_${RANK}"
LOCAL_LORA_DIR="${LOCAL_RANK_DIR}/lora"

log_info "=== [08] 显式归档 PROJECT=${PROJECT_NAME} Rank ${RANK} ==="

if [[ "${SKIP_HF}" -eq 0 && -n "${HF_REPO_ID:-}" ]]; then
  HF_CLI=""
  if command -v hf >/dev/null 2>&1; then HF_CLI="hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then HF_CLI="huggingface-cli"
  else log_error "未找到 hf/huggingface-cli"; exit 1; fi
  log_info "上传 LoRA 到 HF: ${HF_REPO_ID}/${PROJECT_NAME}/rank_${RANK}/"
  "${HF_CLI}" upload "${HF_REPO_ID}" "${LOCAL_LORA_DIR}" "${PROJECT_NAME}/rank_${RANK}" \
    --include "*.safetensors" \
    --commit-message "Archive ${PROJECT_NAME} rank_${RANK} LoRA"
else
  log_info "跳过 HuggingFace 上传（未配置 HF_REPO_ID 或指定 --skip-hf）"
fi

if [[ "${SKIP_REMOTE_FS}" -eq 0 ]]; then
  if [[ ! -d "${REMOTE_FS_ROOT}" ]]; then
    log_error "远程盘不存在: ${REMOTE_FS_ROOT}"
    exit 1
  fi
  REMOTE_DEST="${REMOTE_ARCHIVE_DIR}/rank_${RANK}"
  mkdir -p "${REMOTE_DEST}/lora" "${REMOTE_DEST}/configs"

  rsync -av --checksum --include="*.safetensors" --exclude="*" "${LOCAL_LORA_DIR}/" "${REMOTE_DEST}/lora/"
  for f in "${LOCAL_LORA_DIR}"/*.safetensors; do
    [[ -f "${f}" ]] || continue
    bn="$(basename "${f}")"
    lsz="$(stat -c%s "${f}")"
    rsz="$(stat -c%s "${REMOTE_DEST}/lora/${bn}" 2>/dev/null || echo 0)"
    if [[ "${lsz}" -ne "${rsz}" ]]; then
      log_error "远端 LoRA 大小不一致: ${bn} (本地=${lsz}, 远端=${rsz})"
      exit 1
    fi
  done
  log_info "LoRA 远端逐文件字节校验 100% 一致"

  for sub in samples samples_fast eval_5seed; do
    if [[ -d "${LOCAL_RANK_DIR}/${sub}" ]] && [[ -n "$(ls -A "${LOCAL_RANK_DIR}/${sub}" 2>/dev/null)" ]]; then
      mkdir -p "${REMOTE_DEST}/${sub}"
      rsync -av --checksum "${LOCAL_RANK_DIR}/${sub}/" "${REMOTE_DEST}/${sub}/"
    fi
  done
  rsync -av "${WORK_ROOT}/configs/" "${REMOTE_DEST}/configs/"
fi

log_info "=== [08] 归档与校验完成 ==="

if [[ "${AUTO_SHUTDOWN}" -eq 1 ]]; then
  trigger_shutdown
fi
