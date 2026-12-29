#!/usr/bin/env bash
# ==============================================================================
# 01_stage_to_tmp.sh
# 一次性把底模、435 主集 7z、128MB LUKS 27 张 Pixiv 补充图与上游 sd-scripts
# 全量拷入 /root/autodl-tmp/tsukiyo_v2/
# 特性：零软链、幂等跳过、配置自动同步（加 --keep-configs 保留旧配置）、
#       sd-scripts 强制锁定 commit、单次密码输入复用、LUKS trap 自动清理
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

# 01 步先同步仓库内最新配置，再加载 _common.sh，避免旧 WORK_ROOT/configs/train.env 静默盖掉新配置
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

WORK_ROOT_DEFAULT="/root/autodl-tmp/tsukiyo_v3"
if [[ -f "${REPO_DIR}/configs/train.env" ]]; then
  WORK_ROOT_FROM_REPO="$(grep -E '^export WORK_ROOT=' "${REPO_DIR}/configs/train.env" | head -n 1 | cut -d'"' -f2 || true)"
  WORK_ROOT_TARGET="${WORK_ROOT_FROM_REPO:-${WORK_ROOT_DEFAULT}}"
else
  WORK_ROOT_TARGET="${WORK_ROOT_DEFAULT}"
fi

if [[ -d "${REPO_DIR}" && "$(realpath "${REPO_DIR}")" != "$(realpath -m "${WORK_ROOT_TARGET}")" ]]; then
  for f in train.env eval_prompts.txt eval_baseline_prompts.txt eval_prompts_5seed.txt eval_baseline_prompts_5seed.txt eval_prompts_fast.txt; do
    sync_config_file "${REPO_DIR}/configs/${f}" "${WORK_ROOT_TARGET}/configs/${f}"
  done
  sync_config_file "${REPO_DIR}/data/training/dataset.toml" "${WORK_ROOT_TARGET}/data/training/dataset.toml"
fi

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

LUKS_OPENED=0
LUKS_MOUNTED=0
SHARED_PASS="${DATASET_PASSWORD:-}"

cleanup_luks() {
  set +e
  if [[ "${LUKS_MOUNTED}" -eq 1 ]]; then
    log_info "正在卸载 LUKS 挂载点: ${LUKS_MOUNT_POINT}"
    umount "${LUKS_MOUNT_POINT}" || umount -l "${LUKS_MOUNT_POINT}"
    LUKS_MOUNTED=0
  fi
  if [[ "${LUKS_OPENED}" -eq 1 ]]; then
    log_info "正在关闭 LUKS 映射: ${LUKS_MAPPER_NAME}"
    cryptsetup close "${LUKS_MAPPER_NAME}"
    LUKS_OPENED=0
  fi
}
trap cleanup_luks EXIT INT TERM

prompt_shared_password_if_needed() {
  if [[ -z "${SHARED_PASS}" ]]; then
    read -r -s -p "请输入数据集密码（7z 与 128MB LUKS 共用，不会写入磁盘）: " SHARED_PASS
    echo "" >&2
  fi
}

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

log_info "=== [01] 初始化本地目录布局: ${WORK_ROOT} ==="
mkdir -p \
  "${WORK_ROOT}/configs" \
  "${DATA_MAIN_DIR}" \
  "${DATA_SUPP_DIR}" \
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
# Step 1: 拷贝 3 个底模真实副本（兼容平铺 /root/autodl-fs 与 models/ 子目录）
# ------------------------------------------------------------------------------
resolve_remote_model() {
  local filename="$1"
  local subdir="$2"
  for cand in \
    "/root/autodl-tmp/tsukiyo_v2/models/${subdir}/${filename}" \
    "${REMOTE_MODELS_DIR}/${filename}" \
    "${REMOTE_MODELS_DIR}/${subdir}/${filename}" \
    "${REMOTE_FS_ROOT}/models/${subdir}/${filename}" \
    "${REMOTE_FS_ROOT}/${filename}"; do
    if [[ -e "${cand}" ]]; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

copy_model_idempotent() {
  local filename="$1"
  local subdir="$2"
  local dst="$3"
  local expected_sha="$4"

  if [[ -L "${dst}" ]]; then
    log_warn "发现非法软链 ${dst}，删除后重新拷贝真实副本"
    rm -f "${dst}"
  fi

  local src=""
  src="$(resolve_remote_model "${filename}" "${subdir}" || true)"

  if [[ -f "${dst}" ]]; then
    if [[ -n "${expected_sha}" ]]; then
      local cur_sha
      cur_sha="$(sha256sum "${dst}" | awk '{print $1}')"
      if [[ "${cur_sha}" == "${expected_sha}" ]]; then
        log_info "底模已存在且 SHA256 匹配，跳过: ${dst}"
        return 0
      else
        log_warn "底模 SHA256 不匹配，重新拷贝: ${dst}"
      fi
    elif [[ -n "${src}" && -f "${src}" ]]; then
      local src_sz dst_sz
      src_sz="$(stat -Lc%s "${src}")"
      dst_sz="$(stat -c%s "${dst}")"
      if [[ "${src_sz}" -eq "${dst_sz}" && "${dst_sz}" -gt 0 ]]; then
        log_info "底模已存在且大小一致 (${dst_sz} bytes)，跳过: ${dst}"
        return 0
      fi
    else
      log_info "本地底模已存在（远程源不可见），跳过: ${dst}"
      return 0
    fi
  fi

  if [[ -z "${src}" || ! -e "${src}" ]]; then
    log_error "在 ${REMOTE_MODELS_DIR} 下找不到远程底模: ${filename}"
    exit 1
  fi

  log_info "拷贝底模: ${src} -> ${dst}"
  cp --dereference --preserve=timestamps "${src}" "${dst}.tmp"
  mv -f "${dst}.tmp" "${dst}"
}

copy_model_idempotent "anima-base-v1.0.safetensors" "diffusion_models" "${DIT_MODEL}" "${DIT_SHA256}"
copy_model_idempotent "qwen_3_06b_base.safetensors" "text_encoders"    "${TE_MODEL}"  "${TE_SHA256}"
copy_model_idempotent "qwen_image_vae.safetensors"  "vae"              "${VAE_MODEL}" "${VAE_SHA256}"

# ------------------------------------------------------------------------------
# Step 2: 解密并解压 435 主集 7z 到 data/01_dataset/
# ------------------------------------------------------------------------------
if [[ "${SKIP_MAIN_7Z:-0}" == "1" || "${EXPECTED_MAIN_COUNT}" -eq 0 ]]; then
  log_info "当前为 V3 27 图纯 LUKS 模式（SKIP_MAIN_7Z=1），跳过 435 主集 7z 解压"
elif cur_main="$(count_images "${DATA_MAIN_DIR}")" && [[ "${cur_main}" -eq "${EXPECTED_MAIN_COUNT}" ]]; then
  log_info "01_dataset 已有 ${cur_main}/${EXPECTED_MAIN_COUNT} 张图，跳过 7z 解压"
else
  if [[ ! -f "${REMOTE_MAIN_7Z}" ]]; then
    log_error "找不到主集 7z 归档: ${REMOTE_MAIN_7Z}"
    exit 1
  fi
  if ! command -v 7z >/dev/null 2>&1; then
    log_error "未安装 7z (p7zip-full)，请先 apt-get install -y p7zip-full"
    exit 1
  fi

  TMP_EXTRACT="${WORK_ROOT}/data/.tmp_extract_01"
  rm -rf "${TMP_EXTRACT}"
  mkdir -p "${TMP_EXTRACT}"

  log_info "正在解压主集 7z: ${REMOTE_MAIN_7Z}"
  if [[ -n "${MAIN_7Z_PASSWORD_FILE}" && -f "${MAIN_7Z_PASSWORD_FILE}" ]]; then
    PASS="$(tr -d '\r\n' < "${MAIN_7Z_PASSWORD_FILE}")"
    7z x -y -p"${PASS}" -o"${TMP_EXTRACT}" "${REMOTE_MAIN_7Z}" >/dev/null
    unset PASS
  elif [[ -n "${MAIN_7Z_PASSWORD:-}" ]]; then
    7z x -y -p"${MAIN_7Z_PASSWORD}" -o"${TMP_EXTRACT}" "${REMOTE_MAIN_7Z}" >/dev/null
  else
    prompt_shared_password_if_needed
    7z x -y -p"${SHARED_PASS}" -o"${TMP_EXTRACT}" "${REMOTE_MAIN_7Z}" >/dev/null
  fi

  copy_images_and_matching_captions "${TMP_EXTRACT}" "${DATA_MAIN_DIR}"
  rm -rf "${TMP_EXTRACT}"
  cur_main="$(count_images "${DATA_MAIN_DIR}")"
  log_info "01_dataset 解压完成，当前图片数: ${cur_main}"
fi

# ------------------------------------------------------------------------------
# Step 3: 只读解锁 128MB LUKS 并拷贝 27 张 Pixiv 补充图
# ------------------------------------------------------------------------------
cur_supp="$(count_images "${DATA_SUPP_DIR}")"
if [[ "${cur_supp}" -eq "${EXPECTED_SUPP_COUNT}" ]]; then
  log_info "02_pixiv_supplement 已有 ${cur_supp}/${EXPECTED_SUPP_COUNT} 张图，跳过 LUKS 拷贝"
else
  if [[ ! -f "${REMOTE_LUKS_IMG}" ]]; then
    log_error "找不到 LUKS 镜像: ${REMOTE_LUKS_IMG}"
    exit 1
  fi
  if ! command -v cryptsetup >/dev/null 2>&1; then
    log_error "未安装 cryptsetup，请先 apt-get install -y cryptsetup"
    exit 1
  fi

  mkdir -p "${LUKS_MOUNT_POINT}"

  if mountpoint -q "${LUKS_MOUNT_POINT}"; then
    umount "${LUKS_MOUNT_POINT}"
  fi
  if [[ -e "/dev/mapper/${LUKS_MAPPER_NAME}" ]]; then
    cryptsetup close "${LUKS_MAPPER_NAME}"
  fi

  log_info "只读解锁 LUKS 镜像: ${REMOTE_LUKS_IMG}"
  if [[ -n "${LUKS_KEYFILE}" && -f "${LUKS_KEYFILE}" ]]; then
    cryptsetup open --readonly --key-file "${LUKS_KEYFILE}" "${REMOTE_LUKS_IMG}" "${LUKS_MAPPER_NAME}"
  elif [[ -n "${LUKS_PASSWORD:-}" ]]; then
    printf '%s' "${LUKS_PASSWORD}" | cryptsetup open --readonly --key-file - "${REMOTE_LUKS_IMG}" "${LUKS_MAPPER_NAME}"
  else
    prompt_shared_password_if_needed
    printf '%s' "${SHARED_PASS}" | cryptsetup open --readonly --key-file - "${REMOTE_LUKS_IMG}" "${LUKS_MAPPER_NAME}"
  fi
  LUKS_OPENED=1

  mount -o ro,noatime "/dev/mapper/${LUKS_MAPPER_NAME}" "${LUKS_MOUNT_POINT}"
  LUKS_MOUNTED=1

  log_info "拷贝 Pixiv 补充图与同名字幕到 ${DATA_SUPP_DIR}（真实副本）"
  copy_images_and_matching_captions "${LUKS_MOUNT_POINT}" "${DATA_SUPP_DIR}"

  cleanup_luks
  cur_supp="$(count_images "${DATA_SUPP_DIR}")"
  log_info "02_pixiv_supplement 拷贝完成，当前图片数: ${cur_supp}"
fi

unset SHARED_PASS
log_info "=== [01] 全量落盘完成，下一步请运行 bash scripts/02_preflight_check.sh ==="
