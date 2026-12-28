#!/usr/bin/env bash
# One-time cloud Linux setup for kohya-ss/sd-scripts (run on the rented GPU machine).
# Assumes an NVIDIA GPU image with Python 3.10+ and PyTorch >= 2.5 (bf16 supported) already installed.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SD_SCRIPTS_DIR="${SD_SCRIPTS_DIR:-$PROJECT_DIR/vendor/sd-scripts}"
REPO_URL="${SD_SCRIPTS_REPO:-https://github.com/kohya-ss/sd-scripts.git}"
MIRROR_URL="${SD_SCRIPTS_MIRROR:-https://ghproxy.net/https://github.com/kohya-ss/sd-scripts.git}"
SD_SCRIPTS_COMMIT="${SD_SCRIPTS_COMMIT:-88ff6b5391e89822d0463df8769591273d0d28b1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
NETWORK_TURBO_FILE="${AUTODL_NETWORK_TURBO_FILE:-/etc/network_turbo}"
SD_TURBO_LOADED=0

# AutoDL docs 学术资源加速: load the proxy for GitHub fetch/clone, then turn it off
# before pip installs / normal traffic (the proxy may affect normal network).
sd_turbo_on() {
  [[ "${AUTODL_USE_TURBO:-1}" == "1" ]] || return 0
  [[ -f "$NETWORK_TURBO_FILE" ]] || return 0
  # shellcheck disable=SC1090
  if source "$NETWORK_TURBO_FILE"; then
    SD_TURBO_LOADED=1
    echo "[setup] sourced $NETWORK_TURBO_FILE (AutoDL academic proxy for GitHub)"
  else
    echo "[setup] WARN: failed to source $NETWORK_TURBO_FILE; continuing without academic proxy" >&2
  fi
}

sd_turbo_off() {
  if [[ "${SD_TURBO_LOADED:-0}" == "1" ]]; then
    unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY no_proxy NO_PROXY || true
    SD_TURBO_LOADED=0
    echo "[setup] unset academic proxy env after GitHub clone/fetch"
  fi
}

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

# Fetch a single pinned commit into a fresh directory (works on GitHub and ghproxy).
fetch_pinned_commit() {
  local dir="$1" url="$2"
  rm -rf -- "$dir"
  mkdir -p "$dir"
  git -C "$dir" init -q
  git -C "$dir" remote add origin "$url"
  if [[ -n "$SD_SCRIPTS_COMMIT" ]] && git -C "$dir" fetch --depth 1 origin "$SD_SCRIPTS_COMMIT" >/dev/null 2>&1; then
    git -C "$dir" checkout -q --detach FETCH_HEAD
    return 0
  fi
  rm -rf -- "$dir"
  return 1
}

if [[ ! -d "$SD_SCRIPTS_DIR/.git" ]]; then
  sd_turbo_on
  mkdir -p "$(dirname "$SD_SCRIPTS_DIR")"
  echo "[setup] cloning sd-scripts -> $SD_SCRIPTS_DIR (pin=${SD_SCRIPTS_COMMIT:-main})"
  if ! fetch_pinned_commit "$SD_SCRIPTS_DIR" "$REPO_URL"; then
    echo "[setup] pinned commit fetch failed from origin; retrying mirror: $MIRROR_URL"
    if ! fetch_pinned_commit "$SD_SCRIPTS_DIR" "$MIRROR_URL"; then
      echo "[setup] WARN: pinned commit $SD_SCRIPTS_COMMIT unavailable; falling back to latest main" >&2
      rm -rf -- "$SD_SCRIPTS_DIR"
      git clone --depth 1 "$REPO_URL" "$SD_SCRIPTS_DIR" || {
        echo "[setup] direct clone failed, retrying via mirror: $MIRROR_URL"
        rm -rf -- "$SD_SCRIPTS_DIR"
        git clone --depth 1 "$MIRROR_URL" "$SD_SCRIPTS_DIR"
      }
    fi
  fi
  sd_turbo_off
else
  cur="$(git -C "$SD_SCRIPTS_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "[setup] sd-scripts already cloned at $SD_SCRIPTS_DIR (HEAD=$cur; keep existing checkout)"
  if [[ -n "$SD_SCRIPTS_COMMIT" && "$cur" != "$SD_SCRIPTS_COMMIT" ]]; then
    echo "[setup] WARN: existing checkout differs from pinned $SD_SCRIPTS_COMMIT; keeping it. Re-clone or git checkout the pin to reproduce." >&2
  fi
fi
echo "[setup] sd-scripts HEAD: $(git -C "$SD_SCRIPTS_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
if [[ ! -f "$SD_SCRIPTS_DIR/anima_train_network.py" ]]; then
  echo "[setup] anima_train_network.py not found in $SD_SCRIPTS_DIR; update sd-scripts (need Anima support)" >&2
  exit 1
fi

echo "[setup] installing sd-scripts Python dependencies (uses the active Python environment)"
# requirements.txt ends with `-e .` (self-install), so pip MUST run from the sd-scripts dir.
( cd "$SD_SCRIPTS_DIR" && "$PYTHON_BIN" -m pip install --disable-pip-version-check -r requirements.txt )

echo "[setup] verifying imports"
"$PYTHON_BIN" - <<'PY'
import accelerate, transformers, safetensors, torch, bitsandbytes
print(f"[setup] ok: torch {torch.__version__}, transformers {transformers.__version__}, accelerate {accelerate.__version__}")
PY
echo "[setup] done. Next: python scripts/verify_assets.py && bash scripts/train_anima_lora.sh"