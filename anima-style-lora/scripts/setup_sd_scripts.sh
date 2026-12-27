#!/usr/bin/env bash
# One-time cloud Linux setup for kohya-ss/sd-scripts (run on the rented GPU machine).
# Assumes an NVIDIA GPU image with Python 3.10+ and PyTorch >= 2.5 (bf16 supported) already installed.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SD_SCRIPTS_DIR="${SD_SCRIPTS_DIR:-$PROJECT_DIR/vendor/sd-scripts}"
REPO_URL="${SD_SCRIPTS_REPO:-https://github.com/kohya-ss/sd-scripts.git}"
MIRROR_URL="${SD_SCRIPTS_MIRROR:-https://ghproxy.net/https://github.com/kohya-ss/sd-scripts.git}"
PYTHON_BIN="${PYTHON_BIN:-python}"

echo "[setup] python: $("$PYTHON_BIN" --version)"
"$PYTHON_BIN" - <<'PY'
import sys
try:
    import torch
except Exception as e:
    raise SystemExit(f"[setup] PyTorch is missing in this Python environment: {e!r}. Pick a cloud image with PyTorch 2.5+ CUDA, then rerun.")
print(f"[setup] torch={torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}")
if not torch.cuda.is_available():
    raise SystemExit("[setup] CUDA GPU is not visible. Check the cloud image / NVIDIA driver, then rerun.")
ver = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
if ver < (2, 5):
    raise SystemExit(f"[setup] torch {torch.__version__} < 2.5; Anima may produce NaN. Pick an image with PyTorch >= 2.5.")
PY

if [[ ! -d "$SD_SCRIPTS_DIR/.git" ]]; then
  mkdir -p "$(dirname "$SD_SCRIPTS_DIR")"
  echo "[setup] cloning sd-scripts -> $SD_SCRIPTS_DIR"
  git clone --depth 1 "$REPO_URL" "$SD_SCRIPTS_DIR" || {
    echo "[setup] direct clone failed, retrying via mirror: $MIRROR_URL"
    rm -rf "$SD_SCRIPTS_DIR"
    git clone --depth 1 "$MIRROR_URL" "$SD_SCRIPTS_DIR"
  }
else
  echo "[setup] sd-scripts already cloned at $SD_SCRIPTS_DIR (skip git pull to keep a tested revision)"
fi
if [[ ! -f "$SD_SCRIPTS_DIR/anima_train_network.py" ]]; then
  echo "[setup] anima_train_network.py not found in $SD_SCRIPTS_DIR; update sd-scripts (need Anima support)" >&2
  exit 1
fi

echo "[setup] installing sd-scripts Python dependencies (uses the active Python environment)"
"$PYTHON_BIN" -m pip install --disable-pip-version-check -r "$SD_SCRIPTS_DIR/requirements.txt"

echo "[setup] verifying imports"
"$PYTHON_BIN" - <<'PY'
import accelerate, transformers, safetensors, torch, bitsandbytes
print(f"[setup] ok: torch {torch.__version__}, transformers {transformers.__version__}, accelerate {accelerate.__version__}")
PY
echo "[setup] done. Next: python scripts/verify_assets.py && bash scripts/train_anima_lora.sh"