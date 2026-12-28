#!/usr/bin/env bash
# ==============================================================================
# 01_stage_to_tmp.sh
# 一次性把底模、hf-mirror 数据集与上游 sd-scripts 全量落盘到 /root/autodl-tmp/tsukiyo_v2/
# 特性：零软链、无 LUKS / 无 7z、幂等跳过、配置自动同步（加 --keep-configs 保留旧配置）、
#       sd-scripts 强制锁定 commit、底模优先复用本地 /root/models 或 /root/autodl-fs，
#       缺失时自动从 hf-mirror.com 拉取。
# 用法: bash scripts/01_stage_to_tmp.sh [--keep-configs]
# ==============================================================================
set -euo pipefail

KEEP_EXISTING_CONFIGS="${KEEP_EXISTING_CONFIGS:-0}"
for arg in "$@"; do
  case "${arg}" in
    --keep-configs) KEEP_EXISTING_CONFIGS=1 ;;
    *) echo "未知参数: ${arg}（支持: --keep-configs）" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

sync_config_file() {
  local src="$1"
  local dst="$2"
  [[ -f "${src}" ]] || return 0
  mkdir -p "$(dirname "${dst}")"
  if [[ ! -f "${dst}" ]]; then
    cp --dereference --preserve=timestamps "${src}" "${dst}"
  elif [[ "${KEEP_EXISTING_CONFIGS}" == "1" ]]; then
    return 0
  elif ! cmp -s "${src}" "${dst}"; then
    cp --dereference --preserve=timestamps "${dst}" "${dst}.bak"
    cp --dereference --preserve=timestamps "${src}" "${dst}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [INFO]  已同步更新配置: ${dst}（旧版备份为 ${dst}.bak）"
  fi
}

WORK_ROOT_DEFAULT="/root/autodl-tmp/tsukiyo_v2"
if [[ -f "${REPO_DIR}/configs/train.env" ]]; then
  WORK_ROOT_FROM_REPO="$(grep -E '^export WORK_ROOT=' "${REPO_DIR}/configs/train.env" | head -n 1 | cut -d'"' -f2 || true)"
  WORK_ROOT_TARGET="${WORK_ROOT_FROM_REPO:-${WORK_ROOT_DEFAULT}}"
else
  WORK_ROOT_TARGET="${WORK_ROOT_DEFAULT}"
fi

if [[ -d "${REPO_DIR}" && "$(realpath "${REPO_DIR}")" != "$(realpath -m "${WORK_ROOT_TARGET}")" ]]; then
  for f in train.env eval_prompts.txt eval_baseline_prompts.txt; do
    sync_config_file "${REPO_DIR}/configs/${f}" "${WORK_ROOT_TARGET}/configs/${f}"
  done
  sync_config_file "${REPO_DIR}/data/training/dataset.toml" "${WORK_ROOT_TARGET}/data/training/dataset.toml"
fi

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

copy_images_and_matching_captions() {
  local src_dir="$1"
  local dst_dir="$2"
  "${PYTHON_BIN}" - "${src_dir}" "${dst_dir}" << 'PYEOF'
import shutil
import sys
from pathlib import Path

src_root = Path(sys.argv[1])
dst_root = Path(sys.argv[2])
dst_root.mkdir(parents=True, exist_ok=True)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

copied_img = 0
copied_txt = 0
for p in sorted(src_root.rglob("*")):
    if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
        continue
    shutil.copy2(p, dst_root / p.name)
    copied_img += 1
    cap = p.with_suffix(".txt")
    if cap.is_file():
        shutil.copy2(cap, dst_root / cap.name)
        copied_txt += 1

print(f"拷贝完成: {copied_img} 张图片, {copied_txt} 份同名 .txt 字幕 -> {dst_root}")
PYEOF
}

log_info "=== [01] 初始化本地目录布局（hf-mirror 版）: ${WORK_ROOT} ==="
mkdir -p \
  "${WORK_ROOT}/configs" \
  "${WORK_ROOT}/cache/huggingface" \
  "${DATA_MAIN_DIR}" \
  "${WORK_ROOT}/data/training" \
  "${WORK_ROOT}/models/diffusion_models" \
  "${WORK_ROOT}/models/text_encoders" \
  "${WORK_ROOT}/models/vae" \
  "${OUTPUTS_ROOT}/rank_32/lora" \
  "${OUTPUTS_ROOT}/rank_32/samples" \
  "${OUTPUTS_ROOT}/rank_32/eval_5seed" \
  "${OUTPUTS_ROOT}/rank_64/lora" \
  "${OUTPUTS_ROOT}/rank_64/samples" \
  "${OUTPUTS_ROOT}/rank_64/eval_5seed"

# ------------------------------------------------------------------------------
# Step 0: 确保上游 sd-scripts 就绪并强制校验/锁定已验证 commit
# ------------------------------------------------------------------------------
if [[ ! -d "${SD_SCRIPTS_DIR}/.git" ]]; then
  log_info "克隆上游 sd-scripts -> ${SD_SCRIPTS_DIR} (branch=${SD_SCRIPTS_BRANCH}, commit=${SD_SCRIPTS_COMMIT})"
  mkdir -p "$(dirname "${SD_SCRIPTS_DIR}")"
  git clone --branch "${SD_SCRIPTS_BRANCH}" "${SD_SCRIPTS_REPO}" "${SD_SCRIPTS_DIR}"
fi

CUR_SD_COMMIT="$(git -C "${SD_SCRIPTS_DIR}" rev-parse HEAD 2>/dev/null || echo "")"
if [[ "${CUR_SD_COMMIT}" != "${SD_SCRIPTS_COMMIT}" ]]; then
  log_info "上游 sd-scripts 当前提交 (${CUR_SD_COMMIT:-unknown}) != 目标 (${SD_SCRIPTS_COMMIT})，正在切换锁定..."
  git -C "${SD_SCRIPTS_DIR}" fetch origin "${SD_SCRIPTS_COMMIT}" --depth 1 2>/dev/null || git -C "${SD_SCRIPTS_DIR}" fetch --all
  git -C "${SD_SCRIPTS_DIR}" checkout "${SD_SCRIPTS_COMMIT}"
else
  log_info "上游 sd-scripts 已锁定目标提交: ${CUR_SD_COMMIT:0:12}"
fi

# ------------------------------------------------------------------------------
# Step 1: 准备 3 个底模真实副本（优先 /root/models 或 /root/autodl-fs，缺失走 hf-mirror）
# ------------------------------------------------------------------------------
resolve_local_model() {
  local filename="$1"
  local subdir="$2"
  for cand in \
    "${REMOTE_MODELS_DIR}/${filename}" \
    "${REMOTE_MODELS_DIR}/${subdir}/${filename}" \
    "/root/models/${filename}" \
    "/root/models/${subdir}/${filename}" \
    "${REMOTE_FS_ROOT}/models/${subdir}/${filename}" \
    "${REMOTE_FS_ROOT}/${filename}"; do
    if [[ -e "${cand}" ]]; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

download_model_from_hfmirror() {
  local repo_file="$1"
  local dst="$2"
  log_info "从 ${HF_ENDPOINT} (${HF_MODEL_REPO}) 下载底模: ${repo_file} -> ${dst}"
  "${PYTHON_BIN}" - "${HF_MODEL_REPO}" "${repo_file}" "${dst}" << 'PYEOF'
import os
import shutil
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, filename, dst_str = sys.argv[1], sys.argv[2], sys.argv[3]
dst = Path(dst_str)
dst.parent.mkdir(parents=True, exist_ok=True)
token = os.environ.get("HF_TOKEN") or None
cached = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model", token=token)
tmp = dst.with_suffix(dst.suffix + ".tmp")
shutil.copy2(cached, tmp)
os.replace(tmp, dst)
PYEOF
}

stage_model_idempotent() {
  local filename="$1"
  local subdir="$2"
  local repo_file="$3"
  local dst="$4"
  local expected_sha="$5"

  if [[ -L "${dst}" ]]; then
    log_warn "发现非法软链 ${dst}，删除后重新拷贝真实副本"
    rm -f "${dst}"
  fi

  if [[ -f "${dst}" ]]; then
    if [[ -n "${expected_sha}" ]]; then
      local cur_sha
      cur_sha="$(sha256sum "${dst}" | awk '{print $1}')"
      if [[ "${cur_sha}" == "${expected_sha}" ]]; then
        log_info "底模已存在且 SHA256 匹配，跳过: ${dst}"
        return 0
      else
        log_warn "底模 SHA256 不匹配，重新准备: ${dst}"
      fi
    else
      log_info "本地底模已存在，跳过: ${dst}"
      return 0
    fi
  fi

  local src=""
  src="$(resolve_local_model "${filename}" "${subdir}" || true)"
  if [[ -n "${src}" && -e "${src}" ]]; then
    log_info "拷贝本地/网盘底模: ${src} -> ${dst}"
    cp --dereference --preserve=timestamps "${src}" "${dst}.tmp"
    mv -f "${dst}.tmp" "${dst}"
  else
    download_model_from_hfmirror "${repo_file}" "${dst}"
  fi
}

stage_model_idempotent "anima-base-v1.0.safetensors" "diffusion_models" "split_files/diffusion_models/anima-base-v1.0.safetensors" "${DIT_MODEL}" "${DIT_SHA256}"
stage_model_idempotent "qwen_3_06b_base.safetensors" "text_encoders"    "split_files/text_encoders/qwen_3_06b_base.safetensors"       "${TE_MODEL}"  "${TE_SHA256}"
stage_model_idempotent "qwen_image_vae.safetensors"  "vae"              "split_files/vae/qwen_image_vae.safetensors"                  "${VAE_MODEL}" "${VAE_SHA256}"

# ------------------------------------------------------------------------------
# Step 2: 从 hf-mirror 拉取数据集并展平拷贝真实副本到 data/01_dataset/
# ------------------------------------------------------------------------------
cur_main="$(count_images "${DATA_MAIN_DIR}")"
if [[ "${cur_main}" -eq "${EXPECTED_TOTAL_COUNT}" ]]; then
  log_info "01_dataset 已有 ${cur_main}/${EXPECTED_TOTAL_COUNT} 张图，跳过 hf-mirror 下载"
else
  log_info "从 ${HF_ENDPOINT} 拉取数据集: ${HF_DATASET_REPO} -> ${DATA_MAIN_DIR}"
  TMP_HF_DS="${WORK_ROOT}/data/.tmp_hf_dataset"
  rm -rf "${TMP_HF_DS}"
  mkdir -p "${TMP_HF_DS}"

  "${PYTHON_BIN}" - "${HF_DATASET_REPO}" "${TMP_HF_DS}" << 'PYEOF'
import os
import sys
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
token = os.environ.get("HF_TOKEN") or None
snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    local_dir=local_dir,
    token=token,
)
PYEOF

  copy_images_and_matching_captions "${TMP_HF_DS}" "${DATA_MAIN_DIR}"
  rm -rf "${TMP_HF_DS}"
  cur_main="$(count_images "${DATA_MAIN_DIR}")"
  log_info "hf-mirror 数据集落盘完成，当前图片数: ${cur_main}"
fi

log_info "=== [01] 全量落盘完成（hf-mirror），下一步请运行 bash scripts/02_preflight_check.sh ==="
