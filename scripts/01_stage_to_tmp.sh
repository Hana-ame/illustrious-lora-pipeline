#!/usr/bin/env bash
# ==============================================================================
# 01_stage_to_tmp.sh
# 准备阶段（唯一从外部搬运权重/数据到 /root/autodl-tmp 的步骤）：
#   自动识别 DATASET 来源（目录 / 压缩包 / 直链 URL / hf:user/repo[/subdir]），
#   并将底模、sd-scripts、数据集与配置全部整理到 /root/autodl-tmp/ 内（零软链）。
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

check_project_configured

SHARED_PASS="${DATASET_PASSWORD:-}"

prompt_password_if_needed() {
  if [[ -z "${SHARED_PASS}" ]]; then
    read -r -s -p "请输入压缩包解密密码（不会写入磁盘）: " SHARED_PASS
    echo "" >&2
  fi
}

copy_images_and_matching_captions() {
  local src_dir="$1"
  local dst_dir="$2"
  "${PYTHON_BIN}" - "${src_dir}" "${dst_dir}" << 'COPY_PYEOF'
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

print(f"搬运完成: {copied_img} 张图片, {copied_txt} 份同名 .txt 字幕 -> {dst_root}")
COPY_PYEOF
}

extract_archive_auto() {
  local archive_file="$1"
  local dst_ext="$2"
  local fmt
  fmt="$("${PYTHON_BIN}" - "${archive_file}" << 'FMT_PYEOF'
import sys
from pathlib import Path

p = Path(sys.argv[1])
name = p.name.lower()
if name.endswith(".zip"):
    print("zip"); sys.exit(0)
if name.endswith(".7z"):
    print("7z"); sys.exit(0)
if any(name.endswith(ext) for ext in (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".tar.zst")):
    print("tar"); sys.exit(0)

head = p.read_bytes()[:512]
if head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
    print("zip")
elif head.startswith(b"7z\xbc\xaf\x27\x1c"):
    print("7z")
elif head.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00", b"\x28\xb5\x2f\xfd")) or (len(head) > 262 and head[257:262] == b"ustar"):
    print("tar")
else:
    print("unknown")
FMT_PYEOF
)"
  log_info "自动识别压缩包格式 (${fmt}) 并解压: ${archive_file}"
  case "${fmt}" in
    zip)
      if command -v unzip >/dev/null 2>&1; then
        unzip -q -o "${archive_file}" -d "${dst_ext}"
      else
        "${PYTHON_BIN}" -m zipfile -e "${archive_file}" "${dst_ext}"
      fi
      ;;
    7z)
      if ! command -v 7z >/dev/null 2>&1; then
        log_error "未安装 7z，请先 apt-get install -y p7zip-full"
        exit 1
      fi
      if [[ -n "${SHARED_PASS}" ]]; then
        7z x -y -p"${SHARED_PASS}" -o"${dst_ext}" "${archive_file}" >/dev/null
      elif ! 7z x -y -p"" -o"${dst_ext}" "${archive_file}" >/dev/null 2>&1; then
        prompt_password_if_needed
        7z x -y -p"${SHARED_PASS}" -o"${dst_ext}" "${archive_file}" >/dev/null
      fi
      ;;
    tar)
      tar -xf "${archive_file}" -C "${dst_ext}"
      ;;
    *)
      log_error "无法识别压缩包格式: ${archive_file}（支持 .zip / .7z / .tar.*）"
      exit 1
      ;;
  esac
}

log_info "=== [01] 初始化工作区: ${WORK_ROOT} (PROJECT=${PROJECT_NAME}, TRIGGER='${TRIGGER_WORD}') ==="
mkdir -p \
  "${WORK_ROOT}/configs" \
  "${DATA_DIR}" \
  "${WORK_ROOT}/data/training" \
  "${WORK_ROOT}/models/diffusion_models" \
  "${WORK_ROOT}/models/text_encoders" \
  "${WORK_ROOT}/models/vae" \
  "${WORK_ROOT}/comfy_outputs" \
  "${OUTPUTS_ROOT}/rank_32/lora" \
  "${OUTPUTS_ROOT}/rank_32/samples" \
  "${OUTPUTS_ROOT}/rank_32/samples_fast" \
  "${OUTPUTS_ROOT}/rank_32/eval_5seed" \
  "${OUTPUTS_ROOT}/rank_64/lora" \
  "${OUTPUTS_ROOT}/rank_64/samples" \
  "${OUTPUTS_ROOT}/rank_64/samples_fast" \
  "${OUTPUTS_ROOT}/rank_64/eval_5seed"

# Step 0: 同步配置、渲染提示词、自动生成 dataset.toml 与 ComfyUI 模型路径
cp --dereference --preserve=timestamps "${REPO_DIR}/configs/workflow.conf" "${WORK_ROOT}/configs/workflow.conf"

TRIGGER_PREFIX=""
if [[ -n "${TRIGGER_WORD}" ]]; then
  TRIGGER_PREFIX="${TRIGGER_WORD}, "
fi

"${PYTHON_BIN}" - "${REPO_DIR}/configs" "${WORK_ROOT}/configs" "${TRIGGER_PREFIX}" << 'PROMPT_PYEOF'
import sys
from pathlib import Path

src_dir = Path(sys.argv[1])
dst_dir = Path(sys.argv[2])
prefix = sys.argv[3]

for name in (
    "eval_prompts.txt",
    "eval_baseline_prompts.txt",
    "eval_prompts_fast.txt",
    "eval_prompts_5seed.txt",
    "eval_baseline_prompts_5seed.txt",
):
    src = src_dir / name
    if src.is_file():
        rendered = src.read_text(encoding="utf-8").replace("{TRIGGER_PREFIX}", prefix)
        (dst_dir / name).write_text(rendered, encoding="utf-8")
PROMPT_PYEOF

cat > "${DATASET_TOML}" << EOF
# AutoDL 工作流 V4 自动生成数据集配置
[general]
shuffle_caption = false
caption_extension = ".txt"
keep_tokens = 1

[[datasets]]
resolution = [1024, 1024]
batch_size = ${TRAIN_BATCH_SIZE}
enable_bucket = true
bucket_no_upscale = true
min_bucket_reso = 512
max_bucket_reso = 1536
bucket_reso_steps = 64
flip_aug = false

  [[datasets.subsets]]
  image_dir = "${DATA_DIR}"
  num_repeats = ${NUM_REPEATS}
EOF

cat > "${WORK_ROOT}/configs/comfy_extra_model_paths.yaml" << EOF
autodl_workflow_${PROJECT_NAME}:
    base_path: ${WORK_ROOT}/
    diffusion_models: models/diffusion_models/
    text_encoders: models/text_encoders/
    vae: models/vae/
    loras: |
        outputs/rank_32/lora/
        outputs/rank_64/lora/
EOF

# Step 1: 锁定上游 sd-scripts commit
if [[ ! -d "${SD_SCRIPTS_DIR}/.git" ]]; then
  log_info "克隆上游 sd-scripts -> ${SD_SCRIPTS_DIR}"
  mkdir -p "$(dirname "${SD_SCRIPTS_DIR}")"
  git clone --branch "${SD_SCRIPTS_BRANCH}" "${SD_SCRIPTS_REPO}" "${SD_SCRIPTS_DIR}"
fi
CUR_SD_COMMIT="$(git -C "${SD_SCRIPTS_DIR}" rev-parse HEAD 2>/dev/null || echo "")"
if [[ "${CUR_SD_COMMIT}" != "${SD_SCRIPTS_COMMIT}" ]]; then
  log_info "切换 sd-scripts 到锁定提交: ${SD_SCRIPTS_COMMIT}"
  git -C "${SD_SCRIPTS_DIR}" fetch origin "${SD_SCRIPTS_COMMIT}" --depth 1 2>/dev/null || git -C "${SD_SCRIPTS_DIR}" fetch --all
  git -C "${SD_SCRIPTS_DIR}" checkout "${SD_SCRIPTS_COMMIT}"
else
  log_info "上游 sd-scripts 已锁定提交: ${CUR_SD_COMMIT:0:12}"
fi

# Step 2: 拷贝 3 个底模真实副本（零软链）
resolve_model_source() {
  local filename="$1"
  local subdir="$2"
  for cand in \
    "${LOCAL_SHARED_MODELS_DIR}/${subdir}/${filename}" \
    "${LOCAL_SHARED_MODELS_DIR}/${filename}" \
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

  [[ -L "${dst}" ]] && rm -f "${dst}"
  local src=""
  src="$(resolve_model_source "${filename}" "${subdir}" || true)"

  if [[ -f "${dst}" ]]; then
    if [[ -n "${expected_sha}" ]]; then
      if [[ "$(sha256sum "${dst}" | awk '{print $1}')" == "${expected_sha}" ]]; then
        log_info "底模已就绪 (SHA256 匹配): ${dst}"
        return 0
      fi
    elif [[ -n "${src}" && -f "${src}" && "$(stat -Lc%s "${src}")" -eq "$(stat -c%s "${dst}")" ]]; then
      log_info "底模已就绪: ${dst}"
      return 0
    else
      log_info "本地底模已存在，跳过: ${dst}"
      return 0
    fi
  fi

  if [[ -z "${src}" || ! -e "${src}" ]]; then
    log_error "找不到底模源文件: ${filename}（请放入 ${LOCAL_SHARED_MODELS_DIR} 或 ${REMOTE_MODELS_DIR}）"
    exit 1
  fi

  log_info "搬运底模真实副本: ${src} -> ${dst}"
  cp --dereference --preserve=timestamps "${src}" "${dst}.tmp"
  mv -f "${dst}.tmp" "${dst}"
}

copy_model_idempotent "anima-base-v1.0.safetensors" "diffusion_models" "${DIT_MODEL}" "${DIT_SHA256}"
copy_model_idempotent "qwen_3_06b_base.safetensors" "text_encoders"    "${TE_MODEL}"  "${TE_SHA256}"
copy_model_idempotent "qwen_image_vae.safetensors"  "vae"              "${VAE_MODEL}" "${VAE_SHA256}"

# Step 3: 自动识别 DATASET 来源并搬运到 WORK_ROOT/data/dataset
cur_imgs="$(count_images "${DATA_DIR}")"
if [[ "${EXPECTED_IMAGE_COUNT}" -gt 0 && "${cur_imgs}" -eq "${EXPECTED_IMAGE_COUNT}" ]]; then
  log_info "本地数据集已有 ${cur_imgs}/${EXPECTED_IMAGE_COUNT} 张图，跳过搬运"
elif [[ "${EXPECTED_IMAGE_COUNT}" -eq 0 && "${cur_imgs}" -gt 0 ]]; then
  log_info "本地数据集已有 ${cur_imgs} 张图，跳过搬运（如需重拷请先清空 ${DATA_DIR}）"
else
  SRC="${DATASET_SOURCE_PATH}"
  if [[ "${SRC}" =~ ^https?:// ]]; then
    TMP_URL_DIR="${TMPDIR}/url_dataset_${PROJECT_NAME}"
    TMP_EXT="${TMP_URL_DIR}/extracted"
    rm -rf "${TMP_URL_DIR}"
    mkdir -p "${TMP_EXT}"

    URL_NO_QUERY="${SRC%%\?*}"
    ARCHIVE_BASENAME="$(basename "${URL_NO_QUERY}")"
    [[ -z "${ARCHIVE_BASENAME}" || "${ARCHIVE_BASENAME}" == "/" ]] && ARCHIVE_BASENAME="dataset.bin"
    ARCHIVE_FILE="${TMP_URL_DIR}/${ARCHIVE_BASENAME}"

    log_info "直链下载数据集 -> ${ARCHIVE_FILE}"
    if command -v curl >/dev/null 2>&1; then
      curl -fL --retry 3 --retry-delay 2 -o "${ARCHIVE_FILE}" "${SRC}"
    elif command -v wget >/dev/null 2>&1; then
      wget --tries=3 -O "${ARCHIVE_FILE}" "${SRC}"
    else
      log_error "未找到 curl 或 wget，无法下载直链数据集"
      exit 1
    fi
    extract_archive_auto "${ARCHIVE_FILE}" "${TMP_EXT}"
    copy_images_and_matching_captions "${TMP_EXT}" "${DATA_DIR}"
    rm -rf "${TMP_URL_DIR}"

  elif [[ "${SRC}" == hf:* ]]; then
    HF_SPEC="${SRC#hf:}"
    HF_SPEC="${HF_SPEC#/}"
    TMP_HF="${TMPDIR}/hf_dataset_${PROJECT_NAME}"
    rm -rf "${TMP_HF}"
    mkdir -p "${TMP_HF}"

    log_info "从 Hugging Face 拉取数据集: ${HF_SPEC}"
    SCAN_ROOT="$("${PYTHON_BIN}" - "${HF_SPEC}" "${TMP_HF}" << 'HF_PYEOF'
import os
import sys
from pathlib import Path

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("[ERROR] 缺少 huggingface_hub，请先执行: pip install -U huggingface_hub", file=sys.stderr)
    sys.exit(1)

spec = sys.argv[1].strip().strip("/")
dst_dir = sys.argv[2]
parts = spec.split("/")
if len(parts) < 2:
    print(f"[ERROR] 无效的 hf 数据源格式: hf:{spec}（应为 hf:username/repo 或 hf:username/repo/subdir）", file=sys.stderr)
    sys.exit(1)

repo_id = f"{parts[0]}/{parts[1]}"
subdir = "/".join(parts[2:])
kwargs = {
    "repo_id": repo_id,
    "repo_type": os.environ.get("HF_DATASET_REPO_TYPE", "dataset"),
    "local_dir": dst_dir,
    "token": os.environ.get("HF_TOKEN") or None,
}
if subdir:
    kwargs["allow_patterns"] = [f"{subdir}/*"]

snapshot_download(**kwargs)
scan = Path(dst_dir) / subdir if subdir else Path(dst_dir)
print(str(scan if scan.is_dir() else Path(dst_dir)))
HF_PYEOF
)"
    copy_images_and_matching_captions "${SCAN_ROOT}" "${DATA_DIR}"
    rm -rf "${TMP_HF}"

  elif [[ -d "${SRC}" ]]; then
    log_info "从目录搬运数据集: ${SRC} -> ${DATA_DIR}"
    copy_images_and_matching_captions "${SRC}" "${DATA_DIR}"

  elif [[ -f "${SRC}" ]]; then
    TMP_EXT="${TMPDIR}/extract_${PROJECT_NAME}"
    rm -rf "${TMP_EXT}"
    mkdir -p "${TMP_EXT}"
    extract_archive_auto "${SRC}" "${TMP_EXT}"
    copy_images_and_matching_captions "${TMP_EXT}" "${DATA_DIR}"
    rm -rf "${TMP_EXT}"

  else
    log_error "无法识别或找不到数据源: ${SRC}（支持目录、.7z/.zip/.tar 压缩包、http(s) 直链或 hf:user/repo）"
    exit 1
  fi
fi

unset SHARED_PASS
log_info "=== [01] 准备完成（后续所有磁盘 I/O 均在 /root/autodl-tmp 内完成）==="
