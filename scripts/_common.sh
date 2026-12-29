#!/usr/bin/env bash
# 公共加载逻辑：自动定位仓库与 train.env，提供日志与 GPU flock 锁

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 优先使用 WORK_ROOT 下的 train.env，其次仓库内 configs/train.env
if [[ -n "${TRAIN_ENV_PATH:-}" && -f "${TRAIN_ENV_PATH}" ]]; then
  # shellcheck disable=SC1090
  source "${TRAIN_ENV_PATH}"
elif [[ -f "/root/autodl-tmp/tsukiyo_v3/configs/train.env" ]]; then
  # shellcheck disable=SC1091
  source "/root/autodl-tmp/tsukiyo_v3/configs/train.env"
elif [[ -f "${REPO_DIR}/configs/train.env" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_DIR}/configs/train.env"
else
  echo "[ERROR] 找不到 configs/train.env" >&2
  exit 1
fi

log_info()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [INFO]  $*"; }
log_warn()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [WARN]  $*" >&2; }
log_error() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR] $*" >&2; }

acquire_gpu_lock() {
  mkdir -p "$(dirname "${GPU_LOCK_FILE}")"
  exec 9>"${GPU_LOCK_FILE}"
  if ! flock -n 9; then
    log_info "等待全局 GPU 锁释放 (${GPU_LOCK_FILE})..."
    flock 9
  fi
  log_info "已获取全局 GPU 锁 (${GPU_LOCK_FILE})"
}

count_images() {
  local dir="$1"
  if [[ ! -d "${dir}" ]]; then
    echo 0
    return
  fi
  find "${dir}" -maxdepth 1 -type f \( \
    -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.webp" \
  \) | wc -l | tr -d ' '
}
