#!/usr/bin/env bash
# ==============================================================================
# 04_train_comfy.sh
# 24GB 边训边用 ComfyUI 实时让路入口（WebSocket <2ms 秒停，出图完成 0s 立即恢复）
# 用法: bash scripts/04_train_comfy.sh [rank:32|64]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

RANK="${1:-${DEFAULT_RANK:-32}}"
shift $(( $# > 0 ? 1 : 0 ))
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

GUARD_PID=""
TRAIN_PID=""

cleanup() {
  set +e
  if [[ -n "${GUARD_PID}" ]]; then
    kill "${GUARD_PID}" 2>/dev/null || true
    wait "${GUARD_PID}" 2>/dev/null || true
  fi
  if [[ -f "${TRAIN_PGID_FILE}" ]]; then
    local pgid
    pgid="$(cat "${TRAIN_PGID_FILE}" 2>/dev/null || true)"
    if [[ -n "${pgid}" ]]; then kill -CONT -- "-${pgid}" 2>/dev/null || true; fi
    rm -f "${TRAIN_PGID_FILE}"
  fi
}
trap cleanup EXIT INT TERM

"${PYTHON_BIN}" "${SCRIPT_DIR}/comfy_pause_guard.py" \
  --pgid-file "${TRAIN_PGID_FILE}" \
  --force-pause-file "${FORCE_PAUSE_FILE}" \
  --host "${COMFY_HOST}" \
  --port "${COMFY_PORT}" \
  --resume-delay "${COMFY_RESUME_DELAY:-0}" \
  --exit-when-train-done &
GUARD_PID=$!

log_info "启动 Rank ${RANK} 训练（ComfyUI 实时让路已激活，0s 立即恢复）"
setsid bash "${SCRIPT_DIR}/04_train_rank${RANK}.sh" "$@" &
TRAIN_PID=$!
echo "${TRAIN_PID}" > "${TRAIN_PGID_FILE}"

wait "${TRAIN_PID}"
exit $?
