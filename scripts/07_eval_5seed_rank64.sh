#!/usr/bin/env bash
# 07_eval_5seed_rank64.sh — Rank 64 独立 5-seed 评测（用法: bash scripts/07_eval_5seed_rank64.sh [epoch=10] [weight=1.0]）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/_eval_5seed_common.sh" 64 "${1:-10}" "${2:-1.0}"
