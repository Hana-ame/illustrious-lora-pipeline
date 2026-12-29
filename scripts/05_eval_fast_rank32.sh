#!/usr/bin/env bash
# 兼容入口：独立 05_eval_fast_rank32.sh 已合并进 05_eval_resident_rank32.sh。
# 单独运行本脚本会直接转为单进程合并评测（快验 + 全量，同一常驻进程，无 05fast -> 05 冷启动）。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[INFO] 05fast 已合并进 05_eval_resident_rank32.sh，转交合并常驻评测（快验+全量同一进程）..." >&2
exec bash "${SCRIPT_DIR}/05_eval_resident_rank32.sh" "$@"
