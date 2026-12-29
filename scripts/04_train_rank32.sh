#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
exec bash "${SCRIPT_DIR}/_train_rank_common.sh" 32 "${RANK32_ALPHA}" "$@"
