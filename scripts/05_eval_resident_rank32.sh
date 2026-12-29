#!/usr/bin/env bash
# 05_eval_resident_rank32.sh — Rank 32 单进程常驻显存评测（epoch 10/20 共 84 张图零冷启）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/_eval_resident_common.sh" 32 "$@"
