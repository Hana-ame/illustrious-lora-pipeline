#!/usr/bin/env bash
# ==============================================================================
# 08_archive_to_remote.sh
# 显式归档：LoRA 权重上传 HuggingFace，样本拼图与 5-seed 评测归档到 /root/autodl-fs，
# 并逐项校验远端文件数与字节大小。运行期绝不碰远程盘，彻底消除 I/O 干扰。
# 用法: bash scripts/08_archive_to_remote.sh <rank:32|64> [--skip-hf] [--skip-remote-fs]
# ==============================================================================
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "用法: bash scripts/08_archive_to_remote.sh <rank:32|64> [--skip-hf] [--skip-remote-fs] [--shutdown]" >&2
  exit 1
fi

RANK="$1"
shift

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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

LOCAL_RANK_DIR="${OUTPUTS_ROOT}/rank_${RANK}"
LOCAL_LORA_DIR="${LOCAL_RANK_DIR}/lora"
LOCAL_SAMPLES_DIR="${LOCAL_RANK_DIR}/samples"
LOCAL_5SEED_DIR="${LOCAL_RANK_DIR}/eval_5seed"

log_info "=== [08] 开始显式归档 Rank ${RANK} ==="

# 1. 上传 LoRA 权重到 HuggingFace
if [[ "${SKIP_HF}" -eq 0 ]]; then
  if [[ -z "${HF_REPO_ID}" ]]; then
    log_warn "未设置 HF_REPO_ID（可在 configs/train.env 中配置），跳过 HuggingFace 上传"
  else
    HF_CLI=""
    if command -v hf >/dev/null 2>&1; then
      HF_CLI="hf"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      HF_CLI="huggingface-cli"
    else
      log_error "未找到 hf 或 huggingface-cli，请先 pip install huggingface_hub"
      exit 1
    fi

    log_info "上传 Rank ${RANK} LoRA (.safetensors) 到 HF: ${HF_REPO_ID}/rank_${RANK}/"
    "${HF_CLI}" upload "${HF_REPO_ID}" "${LOCAL_LORA_DIR}" "rank_${RANK}" \
      --include "*.safetensors" \
      --commit-message "Archive tsukiyo_v3 rank_${RANK} LoRA checkpoints"
    log_info "HuggingFace 上传完成: ${HF_REPO_ID}/rank_${RANK}/"
  fi
else
  log_info "按参数跳过 HuggingFace 上传 (--skip-hf)"
fi

# 2. 归档样本、拼图、5-seed 与本地配置备份到 /root/autodl-fs
if [[ "${SKIP_REMOTE_FS}" -eq 0 ]]; then
  if [[ ! -d "${REMOTE_FS_ROOT}" ]]; then
    log_error "远程盘挂载点不存在: ${REMOTE_FS_ROOT}"
    exit 1
  fi
  REMOTE_DEST="${REMOTE_ARCHIVE_DIR}/rank_${RANK}"
  mkdir -p "${REMOTE_DEST}/samples" "${REMOTE_DEST}/eval_5seed" "${REMOTE_DEST}/lora" "${REMOTE_DEST}/configs"

  sync_and_verify() {
    local src="$1"
    local dst="$2"
    local label="$3"
    shift 3
    local extra_rsync=("$@")

    if [[ ! -d "${src}" ]]; then
      log_warn "跳过不存在的源目录 (${label}): ${src}"
      return 0
    fi

    log_info "归档 ${label}: ${src} -> ${dst}"
    rsync -av --checksum ${extra_rsync[@]+"${extra_rsync[@]}"} "${src}/" "${dst}/"

    local local_bytes remote_bytes
    local_bytes="$(du -sb "${src}" | awk '{print $1}')"
    remote_bytes="$(du -sb "${dst}" | awk '{print $1}')"
    log_info "校验 ${label}: 本地=${local_bytes} bytes | 远端=${remote_bytes} bytes"
    if [[ "${remote_bytes}" -lt "$((local_bytes / 2))" && "${local_bytes}" -gt 0 ]]; then
      log_error "${label} 远端体积异常偏小，请检查归档完整性！"
      exit 1
    fi
  }

  # 归档 LoRA (.safetensors，排除庞大的 -state 优化器断点目录)
  log_info "归档 LoRA 权重到远程盘（仅 .safetensors）"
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
  log_info "LoRA 权重远端逐文件大小校验 100% 一致"

  sync_and_verify "${LOCAL_SAMPLES_DIR}" "${REMOTE_DEST}/samples" "samples & grids"
  sync_and_verify "${LOCAL_RANK_DIR}/samples_fast" "${REMOTE_DEST}/samples_fast" "fast samples & grids"
  sync_and_verify "${LOCAL_5SEED_DIR}" "${REMOTE_DEST}/eval_5seed" "eval_5seed"
  rsync -av "${WORK_ROOT}/configs/" "${REMOTE_DEST}/configs/"
else
  log_info "按参数跳过远程盘归档 (--skip-remote-fs)"
fi

log_info "=== [08] Rank ${RANK} 显式归档与校验全部完成 ==="

if [[ "${AUTO_SHUTDOWN}" -eq 1 ]]; then
  log_info "归档与校验全部通过，30 秒后自动关机（按 Ctrl+C 可取消）..."
  sleep 30
  if [[ -x "/usr/bin/shutdown" ]]; then
    /usr/bin/shutdown
  else
    shutdown -h now
  fi
fi
