#!/usr/bin/env bash
# ==============================================================================
# 02_preflight_check.sh
# 强校验：零软链、全路径在 /root/autodl-tmp/ 下、sd-scripts commit 锁定、
# 3 底模 SHA256、图文 1:1 齐备与触发词检查、workflow.conf 与 dataset.toml 一致性
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

check_project_configured

FAILURES=0
fail() { log_error "[FAIL] $*"; FAILURES=$((FAILURES + 1)); }
pass() { log_info  "[PASS] $*"; }

log_info "=== [02] Preflight 强校验 (PROJECT=${PROJECT_NAME}) ==="

# 1. 零软链
if [[ ! -d "${WORK_ROOT}" ]]; then
  fail "工作目录不存在: ${WORK_ROOT}"
else
  SYMLINKS="$(find "${WORK_ROOT}" -type l 2>/dev/null || true)"
  if [[ -n "${SYMLINKS}" ]]; then
    fail "检测到非法软链:\n${SYMLINKS}"
  else
    pass "零软链检查通过 (${WORK_ROOT})"
  fi
fi

# 2. 全路径严格落在 /root/autodl-tmp/ 下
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
check_under_tmp "${DATA_DIR}"
check_under_tmp "${DATASET_TOML}"
check_under_tmp "${DIT_MODEL}"
check_under_tmp "${TE_MODEL}"
check_under_tmp "${VAE_MODEL}"
check_under_tmp "${SD_SCRIPTS_DIR}"

# 3. sd-scripts commit 校验
if [[ ! -f "${SD_SCRIPTS_DIR}/anima_train_network.py" ]]; then
  fail "sd-scripts 缺少 anima_train_network.py: ${SD_SCRIPTS_DIR}"
else
  CUR_SD_COMMIT="$(git -C "${SD_SCRIPTS_DIR}" rev-parse HEAD 2>/dev/null || echo "")"
  if [[ -n "${SD_SCRIPTS_COMMIT:-}" && -n "${CUR_SD_COMMIT}" && "${CUR_SD_COMMIT}" != "${SD_SCRIPTS_COMMIT}" ]]; then
    fail "sd-scripts commit 不匹配: 当前=${CUR_SD_COMMIT} != 期望=${SD_SCRIPTS_COMMIT}"
  else
    pass "上游 sd-scripts 就绪 (${CUR_SD_COMMIT:0:12})"
  fi
fi

# 4. 3 个底模 SHA256
check_model() {
  local name="$1" path="$2" expected_sha="$3"
  if [[ ! -f "${path}" || -L "${path}" ]]; then
    fail "${name} 缺失或为软链: ${path}"
    return
  fi
  local sz
  sz="$(stat -c%s "${path}")"
  if [[ "${sz}" -lt 1048576 ]]; then
    fail "${name} 文件异常过小 (${sz} bytes): ${path}"
    return
  fi
  local actual_sha
  actual_sha="$(sha256sum "${path}" | awk '{print $1}')"
  if [[ -n "${expected_sha}" ]]; then
    if [[ "${actual_sha}" != "${expected_sha}" ]]; then
      fail "${name} SHA256 不匹配! 期望=${expected_sha} 实测=${actual_sha}"
    else
      pass "${name} SHA256 校验通过 (${actual_sha:0:16}...)"
    fi
  else
    log_warn "${name} 未配置 SHA256（实测=${actual_sha}）"
    pass "${name} 大小正常 ($((sz / 1048576)) MiB)"
  fi
}

check_model "DiT" "${DIT_MODEL}" "${DIT_SHA256}"
check_model "TE"  "${TE_MODEL}"  "${TE_SHA256}"
check_model "VAE" "${VAE_MODEL}" "${VAE_SHA256}"

# 5. 数据集图文配对 + 触发词 + dataset.toml 一致性
if ! "${PYTHON_BIN}" - << 'PYEOF'
import os, sys
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
data_dir = Path(os.environ["DATA_DIR"])
expected_n = int(os.environ["EXPECTED_IMAGE_COUNT"])
trigger = os.environ.get("TRIGGER_WORD", "").strip()

errors = []
imgs = sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS) if data_dir.is_dir() else []
if not imgs:
    errors.append(f"数据集目录为空: {data_dir}")
if expected_n > 0 and len(imgs) != expected_n:
    errors.append(f"图片数量不符: 实测 {len(imgs)} != 期望 {expected_n}")

missing_txt, empty_txt, missing_trigger = [], [], []
for img in imgs:
    txt = img.with_suffix(".txt")
    if not txt.is_file():
        missing_txt.append(img.name)
        continue
    content = txt.read_text(encoding="utf-8", errors="replace").strip()
    if not content:
        empty_txt.append(txt.name)
    elif trigger and trigger not in content:
        missing_trigger.append(txt.name)

if missing_txt:
    errors.append(f"缺失同名 .txt 字幕 ({len(missing_txt)} 个)，如: {missing_txt[:5]}")
if empty_txt:
    errors.append(f"存在空字幕 ({len(empty_txt)} 个)，如: {empty_txt[:5]}")
if missing_trigger:
    errors.append(f"缺少触发词 '{trigger}' ({len(missing_trigger)} 个)，如: {missing_trigger[:5]}")

toml_path = Path(os.environ["DATASET_TOML"])
if toml_path.is_file():
    cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    ds = cfg.get("datasets", [{}])[0]
    env_bs = int(os.environ["TRAIN_BATCH_SIZE"])
    env_rep = int(os.environ["NUM_REPEATS"])
    if ds.get("batch_size") != env_bs:
        errors.append(f"batch_size 不一致: workflow.conf={env_bs} != dataset.toml={ds.get('batch_size')}")
    sub_rep = ds.get("subsets", [{}])[0].get("num_repeats")
    if sub_rep != env_rep:
        errors.append(f"num_repeats 不一致: workflow.conf={env_rep} != dataset.toml={sub_rep}")

if errors:
    for e in errors:
        print(f"[FAIL] {e}", file=sys.stderr)
    sys.exit(1)

print(f"[PASS] 数据集校验通过: {len(imgs)} 张图，字幕/触发词/dataset.toml 100% 一致")
PYEOF
then
  FAILURES=$((FAILURES + 1))
fi

# 6. 剩余空间检查
AVAIL_GB="$(df -Pk "${TMP_BASE}" | awk 'NR==2 {print int($4/1048576)}')"
if [[ "${AVAIL_GB}" -lt 15 ]]; then
  fail "/root/autodl-tmp 剩余空间不足 15GB（当前 ${AVAIL_GB}GB）"
else
  pass "/root/autodl-tmp 剩余空间充足 (${AVAIL_GB}GB)"
fi

if [[ "${FAILURES}" -gt 0 ]]; then
  log_error "Preflight 校验失败（共 ${FAILURES} 项），中止执行！"
  exit 1
fi
log_info "=== [02] Preflight 强校验全部通过 ==="
