#!/usr/bin/env bash
# ==============================================================================
# 06_build_grids.sh
# 为指定 rank 增量或全量生成每 epoch 对比拼图与跨 epoch 总览图
# 用法:
#   bash scripts/06_build_grids.sh 32              # 全量生成（跳过已存在）+ 总览图
#   bash scripts/06_build_grids.sh 32 --epoch 10   # 仅增量生成 epoch 10 对比拼图
#   bash scripts/06_build_grids.sh 64 --force      # 强制重建全部拼图
# ==============================================================================
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "用法: bash scripts/06_build_grids.sh <rank:32|64> [--epoch N] [--force]" >&2
  exit 1
fi

RANK="$1"
shift
EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

SAMPLES_DIR="${OUTPUTS_ROOT}/rank_${RANK}/samples"
# shellcheck disable=SC2206
WEIGHT_ARR=(${EVAL_WEIGHTS})

log_info "=== [06] 生成 Rank ${RANK} 对比拼图 (${SAMPLES_DIR}) ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_grids.py" \
  --samples_dir "${SAMPLES_DIR}" \
  --weights "${WEIGHT_ARR[@]}" \
  --max_epochs "${MAX_TRAIN_EPOCHS}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

log_info "=== [06] Rank ${RANK} 拼图生成完成 ==="
