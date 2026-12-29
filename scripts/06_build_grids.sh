#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

RANK="${1:-${DEFAULT_RANK:-32}}"
shift $(( $# > 0 ? 1 : 0 ))
EXTRA_ARGS=("$@")

SAMPLES_DIR="${OUTPUTS_ROOT}/rank_${RANK}/samples"
# shellcheck disable=SC2206
WEIGHT_ARR=(${EVAL_WEIGHTS})

log_info "=== [06] 生成 Rank ${RANK} 对比拼图 ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_grids.py" \
  --samples_dir "${SAMPLES_DIR}" \
  --weights "${WEIGHT_ARR[@]}" \
  --max_epochs "${MAX_TRAIN_EPOCHS}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
log_info "=== [06] 拼图完成 ==="
