#!/usr/bin/env bash
# 兼容入口：07 5-seed 评测已合并进 05_eval_resident_rank32.sh（同一个常驻进程里与快验、全量共用 DiT/VAE/TE）。
# 保留原参数形式 [epoch] [weight]：转交合并 05 前写入 EVAL_5SEED_EPOCH / EVAL_5SEED_WEIGHT。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export EVAL_5SEED_EPOCH="${1:-${EVAL_5SEED_EPOCH:-20}}"
export EVAL_5SEED_WEIGHT="${2:-${EVAL_5SEED_WEIGHT:-1.0}}"
echo "[INFO] 07 5-seed 已合并进 05_eval_resident_rank32.sh，转交合并常驻评测（epoch=${EVAL_5SEED_EPOCH}, weight=${EVAL_5SEED_WEIGHT}）..." >&2
exec bash "${SCRIPT_DIR}/05_eval_resident_rank32.sh"
