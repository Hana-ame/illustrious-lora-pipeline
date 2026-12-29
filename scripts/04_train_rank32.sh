#!/usr/bin/env bash
# 04_train_rank32.sh — Rank 32 单进程常驻 20 epoch 训练（仅保存 810 / 1620 步两份 LoRA）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"
exec bash "${SCRIPT_DIR}/_train_rank_common.sh" 32 "${RANK32_ALPHA}" "$@"
