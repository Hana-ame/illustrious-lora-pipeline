#!/usr/bin/env bash
# Cloud GPU machine bootstrap: check torch/CUDA, install sd-scripts, download models from hf-mirror, verify.
# Run from project root: bash scripts/cloud_bootstrap.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

HF_BASE="${HF_ENDPOINT:-https://hf-mirror.com}"
PYTHON_BIN="${PYTHON_BIN:-python}"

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

# 2) sd-scripts + Python deps
bash "$SCRIPT_DIR/setup_sd_scripts.sh"

# 3) Models (download on cloud; hf-mirror is fast on Linux servers)
download_one() {
  local url="$1" out="$2" size="$3" sha="$4" label="$5"
  mkdir -p "$(dirname "$out")"
  if [[ -f "$out" ]] && [[ "$(stat -c%s "$out")" == "$size" ]] && [[ "$(sha256sum "$out" | awk '{print $1}')" == "$sha" ]]; then
    echo "[bootstrap] model OK (exists): $label"
    return 0
  fi
  echo "[bootstrap] downloading $label -> $out ($size bytes)"
  rm -f "$out.part"
  curl -fL --retry 5 --retry-delay 3 -C - -o "$out.part" "$url"
  local got; got="$(stat -c%s "$out.part")"
  if [[ "$got" != "$size" ]]; then echo "[bootstrap] size mismatch for $label: $got != $size" >&2; return 1; fi
  local h; h="$(sha256sum "$out.part" | awk '{print $1}')"
  if [[ "$h" != "$sha" ]]; then echo "[bootstrap] sha256 mismatch for $label: $h != $sha" >&2; return 1; fi
  mv -f "$out.part" "$out"
  echo "[bootstrap] model OK: $label"
}

download_one "$HF_BASE/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors" \
  "$PROJECT_DIR/models/diffusion_models/anima-base-v1.0.safetensors" 4182218328 bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e "Anima Base v1.0 DiT" &
P1=$!
download_one "$HF_BASE/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors" \
  "$PROJECT_DIR/models/text_encoders/qwen_3_06b_base.safetensors" 1192135096 cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba "Qwen3-0.6B text encoder" &
P2=$!
download_one "$HF_BASE/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors" \
  "$PROJECT_DIR/models/vae/qwen_image_vae.safetensors" 253806246 a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f "Qwen-Image VAE" &
P3=$!
download_one "$HF_BASE/LarryAIDraw/WAI-ANIMA1/resolve/main/WAI-ANIMA1.safetensors" \
  "$PROJECT_DIR/models/diffusion_models/WAI-ANIMA1.safetensors" 4182233976 9d5a1e1393c2978d6a979fab38fb0dee00bc2a94e354196c9f3cf2f6f56d5fbf "WAI-ANIMA v1.0 test base (optional)" &
P4=$!
wait "$P1" "$P2" "$P3" "$P4"

# 4) Preflight
"$PYTHON_BIN" scripts/verify_assets.py --dataset-only
"$PYTHON_BIN" scripts/verify_assets.py --skip-hash || echo "[bootstrap] WARN: verify_assets reported issues above (see messages)"
echo "[bootstrap] done. Start training: bash scripts/train_anima_lora.sh"