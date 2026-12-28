#!/usr/bin/env bash
# Upload one LoRA checkpoint to HuggingFace Hub, reading token from the runtime environment.
# Token is never stored in the repo: set HF_TOKEN or HF_TOKEN_FILE (or use HF_HOME token storage).
# Usage:
#   bash scripts/upload_lora_to_hf.sh --check
#   bash scripts/upload_lora_to_hf.sh outputs/rank_sweep/rank_32/lora/<file>.safetensors
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
# shellcheck disable=SC1091
source "$PROJECT_DIR/configs/train.env"

# On AutoDL, HuggingFace Hub access may require the official academic accelerator proxy.
# Sourcing here only affects this upload/preflight process (proxy env vars), never the repo.
if [[ "${AUTODL_USE_TURBO:-1}" != "0" && -f /etc/network_turbo ]]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo
fi

ARGS=(
  "--repo" "$HF_LORA_REPO"
  "--repo-type" "$HF_LORA_REPO_TYPE"
  "--private" "$HF_LORA_PRIVATE"
)
exec "${PYTHON_BIN:-python}" "$SCRIPT_DIR/upload_lora_to_hf.py" "${ARGS[@]}" "$@"