#!/usr/bin/env bash
# Cloud GPU machine bootstrap: check torch/CUDA, dataset preflight, install sd-scripts, prepare models, verify.
# Intended to run from the AutoDL LOCAL data disk, e.g. /root/autodl-tmp/tsukiyo_run/anima-style-lora:
#   cd /root/autodl-tmp/tsukiyo_run/anima-style-lora && bash scripts/cloud_bootstrap.sh
#
# AutoDL notes (official docs 2026-12-28):
#   - Do NOT run from /root/autodl-fs (slow network storage, 20GB free) or from the 30GB system disk.
#   - All models / outputs go under the local data disk; HF/TMP caches are redirected there too.
#   - If /root/autodl-fs has the model file, copy it to local disk and verify size (per docs:
#     important data on file storage, copy to local disk for training I/O). Missing files fall back
#     to downloading from hf-mirror.
#   - Dataset preflight runs BEFORE any multi-GB model download so a broken dataset fails fast.
#   - Optional WAI-ANIMA1 (4.2GB, only for comparison) is skipped by default; set INCLUDE_WAI=1 to fetch it.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# shellcheck disable=SC1091
source "$SCRIPT_DIR/autodl_env.sh"
autodl_assert_local_project "$PROJECT_DIR" || exit 3
autodl_print_storage_hint
autodl_check_free_gb "$PROJECT_DIR" "${AUTODL_BOOTSTRAP_MIN_FREE_GB:-12}" || exit 4

HF_BASE="${HF_ENDPOINT:-https://hf-mirror.com}"
PYTHON_BIN="${PYTHON_BIN:-python}"
INCLUDE_WAI="${INCLUDE_WAI:-0}"
AUTODL_MODEL_SOURCE_DIR="${AUTODL_MODEL_SOURCE_DIR:-$AUTODL_FS_DIR}"

# AutoDL academic proxy for GitHub is handled inside setup_sd_scripts.sh (source
# /etc/network_turbo before clone/fetch, unset before pip installs). Model copies
# from /root/autodl-fs and hf-mirror downloads run without the proxy env.

# 1) PyTorch >= 2.5 + CUDA check (bf16 mandatory)
"$PYTHON_BIN" - <<'PY'
try:
    import torch
except Exception as e:
    raise SystemExit(f"[bootstrap] PyTorch missing in this Python: {e!r}. Choose a cloud image with PyTorch 2.5+ / CUDA 12 and rerun.")
print(f"[bootstrap] torch={torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}")
if not torch.cuda.is_available():
    raise SystemExit("[bootstrap] no CUDA GPU visible; check the rented instance/driver")
if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) < (2, 5):
    raise SystemExit("[bootstrap] PyTorch < 2.5: Anima training can produce NaN; use an image with PyTorch >= 2.5")
PY

# 2) Fail fast on dataset/config before spending time on downloads.
"$PYTHON_BIN" scripts/verify_assets.py --dataset-only

# 3) sd-scripts (pinned commit by default) + Python deps
bash "$SCRIPT_DIR/setup_sd_scripts.sh"

# 4) Models: prefer local file storage copy -> local data disk (verified), else download from hf-mirror.
model_valid() {
  local out="$1" size="$2"
  [[ -f "$out" ]] || return 1
  [[ "$(stat -c%s "$out" 2>/dev/null || echo 0)" == "$size" ]]
}

copy_model_from_fs() {
  local out="$1" size="$2" label="$3"
  local base src got
  base="$(basename "$out")"
  src="$AUTODL_MODEL_SOURCE_DIR/$base"
  [[ -f "$src" ]] || return 1
  got="$(stat -c%s "$src" 2>/dev/null || echo 0)"
  if [[ "$got" != "$size" ]]; then
    echo "[bootstrap] WARN: file-storage copy of $label has size $got != $size; downloading instead" >&2
    return 1
  fi
  echo "[bootstrap] copying $label from file storage -> local disk: $src -> $out"
  rm -f -- "$out.part"
  if ! cp -f -- "$src" "$out.part"; then
    echo "[bootstrap] WARN: copy failed for $label; downloading instead" >&2
    rm -f -- "$out.part"
    return 1
  fi
  if ! model_valid "$out.part" "$size"; then
    echo "[bootstrap] WARN: file-storage copy of $label failed size check; downloading instead" >&2
    rm -f -- "$out.part"
    return 1
  fi
  mv -f -- "$out.part" "$out"
  echo "[bootstrap] model OK from file storage: $label"
  return 0
}

download_one() {
  local url="$1" out="$2" size="$3" label="$4"
  mkdir -p "$(dirname "$out")"
  if model_valid "$out" "$size"; then
    echo "[bootstrap] model OK (exists): $label"
    return 0
  fi
  if autodl_fs_mounted "$AUTODL_MODEL_SOURCE_DIR"; then
    if copy_model_from_fs "$out" "$size" "$label"; then
      return 0
    fi
  else
    echo "[bootstrap] WARN: model source $AUTODL_MODEL_SOURCE_DIR is not a mounted directory; downloading from $HF_BASE" >&2
  fi
  echo "[bootstrap] downloading $label -> $out ($size bytes)"
  rm -f "$out.part"
  curl -fL --retry 5 --retry-delay 3 -C - -o "$out.part" "$url"
  local got; got="$(stat -c%s "$out.part")"
  if [[ "$got" != "$size" ]]; then echo "[bootstrap] size mismatch for $label: $got != $size" >&2; return 1; fi
  mv -f "$out.part" "$out"
  echo "[bootstrap] model OK: $label"
}

download_one "$HF_BASE/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors" \
  "$PROJECT_DIR/models/diffusion_models/anima-base-v1.0.safetensors" 4182218328 "Anima Base v1.0 DiT" &
P1=$!
download_one "$HF_BASE/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors" \
  "$PROJECT_DIR/models/text_encoders/qwen_3_06b_base.safetensors" 1192135096 "Qwen3-0.6B text encoder" &
P2=$!
download_one "$HF_BASE/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors" \
  "$PROJECT_DIR/models/vae/qwen_image_vae.safetensors" 253806246 "Qwen-Image VAE" &
P3=$!
for pid in "$P1" "$P2" "$P3"; do wait "$pid"; done
if [[ "$INCLUDE_WAI" == "1" ]]; then
  download_one "$HF_BASE/LarryAIDraw/WAI-ANIMA1/resolve/main/WAI-ANIMA1.safetensors" \
    "$PROJECT_DIR/models/diffusion_models/WAI-ANIMA1.safetensors" 4182233976 "WAI-ANIMA v1.0 test base (optional)" &
  P4=$!
  wait "$P4"
else
  echo "[bootstrap] skipping optional WAI-ANIMA1 (set INCLUDE_WAI=1 to download; not needed for training)"
fi

# 5) Full preflight: models + dataset/config. Fail hard; never continue to paid training on warnings.
"$PYTHON_BIN" scripts/verify_assets.py
echo "[bootstrap] done (preflight OK)."
echo "[bootstrap] next: full 0-10 run (default EPOCHS=10) generates and archives samples for every epoch:"
echo "[bootstrap]   bash scripts/autodl_run_epoch_comparison.sh"
echo "[bootstrap] optional 1-epoch smoke test:"
echo "[bootstrap]   EPOCHS=1 bash scripts/autodl_run_epoch_comparison.sh"
echo "[bootstrap] add AUTO_SHUTDOWN=1 to auto power off after a successful run (and AUTO_SHUTDOWN_ON_ERROR=1 on failure)."