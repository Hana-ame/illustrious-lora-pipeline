#!/usr/bin/env bash
# 04_train_rank64.sh — Rank 64 单进程常驻 20 epoch 训练（仅保存 810 / 1620 步两份 LoRA）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"
exec bash "${SCRIPT_DIR}/_train_rank_common.sh" 64 "${RANK64_ALPHA}" "$@"
