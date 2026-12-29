#!/usr/bin/env bash
# ==============================================================================
# 02_preflight_check.sh
# 开训前强校验：零软链、全路径在 /root/autodl-tmp/ 下、sd-scripts 版本锁定、
# 3 个底模 SHA256、435 + 27 = 462 张图与 tsukiyo_style 字幕齐备、
# train.env 与 dataset.toml 的 batch_size 一致。
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

FAILURES=0
fail() { log_error "[FAIL] $*"; FAILURES=$((FAILURES + 1)); }
pass() { log_info  "[PASS] $*"; }

log_info "=== [02] 开始 Preflight 强校验 ==="

# 1. 零软链检查
if [[ ! -d "${WORK_ROOT}" ]]; then
  fail "工作目录不存在: ${WORK_ROOT}"
else
  SYMLINKS="$(find "${WORK_ROOT}" -type l 2>/dev/null || true)"
  if [[ -n "${SYMLINKS}" ]]; then
    fail "检测到非法软链（严禁任何软链）:\n${SYMLINKS}"
  else
    pass "零软链检查通过 (${WORK_ROOT})"
  fi
fi

# 2. 全路径 realpath 必须在 /root/autodl-tmp/ 下
check_under_tmp() {
  local p="$1"
  if [[ ! -e "${p}" ]]; then
    fail "路径不存在: ${p}"
    return
  fi
  local rp
  rp="$(realpath "${p}")"
  if [[ "${rp}" != /root/autodl-tmp/* ]]; then
    fail "路径未落在 /root/autodl-tmp/ 下: ${p} -> ${rp}"
  else
    pass "路径隔离正常: ${rp}"
  fi
}

check_under_tmp "${WORK_ROOT}"
check_under_tmp "${DATA_MAIN_DIR}"
check_under_tmp "${DATA_SUPP_DIR}"
check_under_tmp "${DATASET_TOML}"
check_under_tmp "${DIT_MODEL}"
check_under_tmp "${TE_MODEL}"
check_under_tmp "${VAE_MODEL}"
check_under_tmp "${SD_SCRIPTS_DIR}"

if [[ ! -f "${SD_SCRIPTS_DIR}/anima_train_network.py" ]]; then
  fail "sd-scripts 缺少 anima_train_network.py: ${SD_SCRIPTS_DIR}"
else
  CUR_SD_COMMIT="$(git -C "${SD_SCRIPTS_DIR}" rev-parse HEAD 2>/dev/null || echo "")"
  if [[ -n "${SD_SCRIPTS_COMMIT:-}" && -n "${CUR_SD_COMMIT}" && "${CUR_SD_COMMIT}" != "${SD_SCRIPTS_COMMIT}" ]]; then
    fail "sd-scripts commit 不匹配: 当前=${CUR_SD_COMMIT} != 期望=${SD_SCRIPTS_COMMIT}（请重跑 01_stage_to_tmp.sh）"
  else
    pass "上游 sd-scripts 就绪: ${SD_SCRIPTS_DIR} (${CUR_SD_COMMIT:0:12})"
  fi
fi

# 3. 3 个底模文件完整性 + SHA256 校验
check_model() {
  local name="$1"
  local path="$2"
  local expected_sha="$3"

  if [[ ! -f "${path}" || -L "${path}" ]]; then
    fail "${name} 缺失或为软链: ${path}"
    return
  fi
  local sz
  sz="$(stat -c%s "${path}")"
  if [[ "${sz}" -lt 1048576 ]]; then
    fail "${name} 文件过小 (${sz} bytes)，疑似损坏: ${path}"
    return
  fi

  local actual_sha
  actual_sha="$(sha256sum "${path}" | awk '{print $1}')"
  if [[ -n "${expected_sha}" ]]; then
    if [[ "${actual_sha}" != "${expected_sha}" ]]; then
      fail "${name} SHA256 不匹配! 期望=${expected_sha} 实测=${actual_sha}"
    else
      pass "${name} SHA256 强校验通过 (${actual_sha:0:16}...)"
    fi
  else
    log_warn "${name} 未在 train.env 中锁定 SHA256（实测=${actual_sha}，建议回填锁定）"
    pass "${name} 文件存在且大小正常 ($((sz / 1048576)) MiB)"
  fi
}

check_model "DiT (anima-base-v1.0)" "${DIT_MODEL}" "${DIT_SHA256}"
check_model "TE  (qwen_3_06b_base)" "${TE_MODEL}"  "${TE_SHA256}"
check_model "VAE (qwen_image_vae)"  "${VAE_MODEL}" "${VAE_SHA256}"

# 4. 435 + 27 = 462 张图与同名 .txt 及 tsukiyo_style 触发词校验 + dataset.toml batch_size 一致性校验
if ! "${PYTHON_BIN}" - << 'PYEOF'
import os
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
trigger = os.environ["TRIGGER_WORD"]
checks = []
if int(os.environ["EXPECTED_MAIN_COUNT"]) > 0:
    checks.append(("01_dataset", Path(os.environ["DATA_MAIN_DIR"]), int(os.environ["EXPECTED_MAIN_COUNT"])))
checks.append(("02_pixiv_supplement", Path(os.environ["DATA_SUPP_DIR"]), int(os.environ["EXPECTED_SUPP_COUNT"])))
expected_total = int(os.environ["EXPECTED_TOTAL_COUNT"])

errors = []
total_imgs = 0

for label, directory, expected_n in checks:
    if not directory.is_dir():
        errors.append(f"{label} 目录不存在: {directory}")
        continue
    imgs = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    total_imgs += len(imgs)
    if len(imgs) != expected_n:
        errors.append(f"{label} 图片数量不符: 实测 {len(imgs)} != 期望 {expected_n}")

    missing_txt = []
    empty_txt = []
    missing_trigger = []
    for img in imgs:
        txt = img.with_suffix(".txt")
        if not txt.is_file():
            missing_txt.append(img.name)
            continue
        content = txt.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            empty_txt.append(txt.name)
        elif trigger not in content:
            missing_trigger.append(txt.name)

    if missing_txt:
        errors.append(f"{label} 缺失 .txt 字幕 ({len(missing_txt)} 个)，例如: {missing_txt[:5]}")
    if empty_txt:
        errors.append(f"{label} 存在空字幕 ({len(empty_txt)} 个)，例如: {empty_txt[:5]}")
    if missing_trigger:
        errors.append(f"{label} 缺少触发词 '{trigger}' ({len(missing_trigger)} 个)，例如: {missing_trigger[:5]}")

if total_imgs != expected_total:
    errors.append(f"总图片数不符: 实测 {total_imgs} != 期望 {expected_total}")

toml_path = Path(os.environ["DATASET_TOML"])
if toml_path.is_file():
    cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    env_bs = int(os.environ["TRAIN_BATCH_SIZE"])
    toml_bs = cfg.get("datasets", [{}])[0].get("batch_size")
    if toml_bs != env_bs:
        errors.append(
            f"batch_size 不一致: train.env TRAIN_BATCH_SIZE={env_bs} != dataset.toml batch_size={toml_bs}"
        )

if errors:
    for e in errors:
        print(f"[FAIL] {e}", file=sys.stderr)
    sys.exit(1)

print(f"[PASS] 数据集校验通过: 共 {total_imgs} 张图，字幕与触发词 '{trigger}' 100% 齐备，batch_size 一致")
PYEOF
then
  FAILURES=$((FAILURES + 1))
fi

# 5. dataset.toml 与评测 prompt 文件检查
for f in \
  "${DATASET_TOML}" \
  "${EVAL_PROMPTS_FILE}" \
  "${EVAL_BASELINE_PROMPTS_FILE}" \
  "${EVAL_5SEED_PROMPTS_FILE}" \
  "${EVAL_5SEED_BASELINE_PROMPTS_FILE}" \
  "${EVAL_FAST_PROMPTS_FILE}"; do
  if [[ ! -s "${f}" ]]; then
    fail "配置文件缺失或为空: ${f}"
  else
    pass "配置文件就绪: ${f}"
  fi
done

# 6. /root/autodl-tmp 剩余空间检查（低于 15GB 告警）
AVAIL_KB="$(df -Pk "${WORK_ROOT}" | awk 'NR==2 {print $4}')"
AVAIL_GB="$((AVAIL_KB / 1048576))"
if [[ "${AVAIL_GB}" -lt 15 ]]; then
  fail "/root/autodl-tmp 可用空间不足 15GB（当前仅 ${AVAIL_GB}GB）"
else
  pass "/root/autodl-tmp 可用空间充足 (${AVAIL_GB}GB)"
fi

if [[ "${FAILURES}" -gt 0 ]]; then
  log_error "Preflight 校验失败（共 ${FAILURES} 项错误），严禁带病开训！"
  exit 1
fi

log_info "=== [02] Preflight 强校验全部通过 ==="
