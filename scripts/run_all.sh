#!/usr/bin/env bash
# ==============================================================================
# run_all.sh — AutoDL 工作流 V4 一键全流程入口（默认跑完校验归档后自动关机）
#
# 用法:
#   bash scripts/run_all.sh                        # 完整流程 + 默认跑完自动关机
#   bash scripts/run_all.sh --fast-eval            # 训练 + 4分钟快验 + 归档 + 自动关机
#   bash scripts/run_all.sh --with-comfy           # 启用 ComfyUI 实时让路守护器 + 跑完自动关机
#   bash scripts/run_all.sh --rank 64 --no-shutdown
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

check_project_configured

RANK="${DEFAULT_RANK:-32}"
FAST_EVAL=0
WITH_COMFY=0
DO_SHUTDOWN="${AUTO_SHUTDOWN_DEFAULT:-1}"
SKIP_HF_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rank) RANK="$2"; shift 2 ;;
    --fast-eval) FAST_EVAL=1; shift ;;
    --with-comfy) WITH_COMFY=1; shift ;;
    --no-shutdown) DO_SHUTDOWN=0; shift ;;
    --shutdown) DO_SHUTDOWN=1; shift ;;
    --skip-hf) SKIP_HF_FLAG="--skip-hf"; shift ;;
    *) echo "未知参数: $1" >&2; exit 1 ;;
  esac
done

log_info "=== [run_all] 启动 AutoDL 工作流 V4 | PROJECT=${PROJECT_NAME} | Rank=${RANK} | AutoShutdown=${DO_SHUTDOWN} ==="

# 1. Preflight + 建缓存
bash "${SCRIPT_DIR}/02_preflight_check.sh"
bash "${SCRIPT_DIR}/03_build_cache.sh"

# 2. 训练（可选挂载 ComfyUI 实时让路守护器）
if [[ "${WITH_COMFY}" -eq 1 ]]; then
  bash "${SCRIPT_DIR}/04_train_comfy.sh" "${RANK}"
else
  bash "${SCRIPT_DIR}/04_train_rank${RANK}.sh"
fi

# 3. 评测 + 拼图
if [[ "${FAST_EVAL}" -eq 1 ]]; then
  bash "${SCRIPT_DIR}/05_eval_fast.sh" "${RANK}"
else
  bash "${SCRIPT_DIR}/05_eval_resident_rank${RANK}.sh"
  bash "${SCRIPT_DIR}/06_build_grids.sh" "${RANK}"
fi

# 4. 显式归档 + （默认）自动关机
SHUTDOWN_FLAG=""
if [[ "${DO_SHUTDOWN}" -eq 1 ]]; then
  SHUTDOWN_FLAG="--shutdown"
fi
bash "${SCRIPT_DIR}/08_archive_to_remote.sh" "${RANK}" ${SKIP_HF_FLAG} ${SHUTDOWN_FLAG}
