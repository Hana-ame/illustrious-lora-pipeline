#!/usr/bin/env bash
# 一次性安装：torch/加速库检查 → sd-scripts → requirements → 自检
# 目标环境：Linux + NVIDIA GPU（AutoDL 等租用实例，Ubuntu 20.04/22.04，Python 3.10+）
# 可重复执行（幂等）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
set -a; source "$ROOT/config/pipeline.env"; set +a

PY="${PYTHON:-python}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PIP_DISABLE_PIP_VERSION_CHECK=1

log() { echo "[install] $*"; }

# 国内机器自动开学术加速（AutoDL 提供 /etc/network_turbo；不存在就忽略）
if [ -f /etc/network_turbo ] && [ "${USE_NETWORK_TURBO:-1}" = "1" ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
fi

# ---- 1. 基础工具 ----
log "python: $($PY -V 2>&1)"
if ! command -v git >/dev/null 2>&1; then
  log "缺 git，尝试 apt-get 安装…"
  (apt-get update -qq && apt-get install -y -qq git curl) || log "⚠ apt-get 装 git 失败，请手动装"
fi

# ---- 2. torch（镜像里一般已带；只有缺 torch 才装）----
# 只支持 NVIDIA CUDA：本流水线的 sd-scripts / onnxruntime-gpu(WD14) / RealESRGAN 超分 / diffusers 验收全走 CUDA
if ! $PY -c "import torch" >/dev/null 2>&1; then
  TORCH_IDX="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
  GPU_NAMES="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"
  if [[ "$GPU_NAMES" =~ (RTX[[:space:]]?50[0-9]{2}|B100|B200|GB200|Blackwell) ]] && [ "$TORCH_IDX" = "https://download.pytorch.org/whl/cu124" ]; then
    TORCH_IDX="https://download.pytorch.org/whl/cu128"
    log "检测到 50 系/Blackwell → 自动改用 cu128 torch 源（要覆盖请改 pipeline.env 的 TORCH_INDEX_URL）"
  fi
  log "缺 torch，安装（index-url=$TORCH_IDX）…"
  $PY -m pip install --no-cache-dir torch torchvision --index-url "$TORCH_IDX"
fi
$PY - <<'PYEOF'
import torch, sys
if getattr(torch.version, "hip", None):
    print(f"[install] ✗ 检测到 AMD ROCm/HIP（torch {torch.__version__}, hip {torch.version.hip}）")
    print("[install]   本流水线只支持 NVIDIA CUDA（sd-scripts/onnxruntime-gpu/sdpa/spandrel 超分都按 CUDA 写）；请换 NVIDIA 卡 + CUDA 镜像")
    sys.exit(1)
if torch.version.cuda is None:
    print(f"[install] ✗ 当前 torch {torch.__version__} 不是 CUDA 版（CPU-only / AMD 镜像）→ 请换 NVIDIA CUDA 镜像，或在 pipeline.env 设 TORCH_INDEX_URL 后删掉 torch 重跑 install.sh")
    sys.exit(1)
print(f"[install] torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability(0)
    print(f"[install] GPU: {torch.cuda.get_device_name(0)}  显存 {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB  CC {cc}")
    if cc[0] < 8:
        print(f"[install] ✗ CC {cc[0]}.{cc[1]} < 8.0（V100/T4/20 系等）不支持 bf16 硬件加速；请换 30 系/40 系/50 系或 A 系（Ampere+）")
        sys.exit(1)
PYEOF

# ---- 3. sd-scripts（kohya-ss，官方 main 分支）----
DS="$ROOT/vendor/sd-scripts"
SD_COMMIT="${SD_SCRIPTS_COMMIT:-}"
if [ ! -f "$DS/sdxl_train_network.py" ]; then
  rm -rf "$DS"
  if [ -n "$SD_COMMIT" ]; then
    log "clone sd-scripts @ $SD_COMMIT…"
    mkdir -p "$DS"
    if git -C "$DS" init -q && git -C "$DS" remote add origin https://github.com/kohya-ss/sd-scripts.git \
      && git -C "$DS" fetch --depth 1 origin "$SD_COMMIT" && git -C "$DS" checkout -q --detach FETCH_HEAD; then
      :
    else
      log "⚠ 固定 commit $SD_COMMIT 拉取失败 → 回退 main（建议网络恢复后删 vendor/sd-scripts 重试）"
      rm -rf "$DS"
      git clone --depth 1 https://github.com/kohya-ss/sd-scripts.git "$DS" || {
        log "github clone 失败，试镜像 gitee…"; rm -rf "$DS"; git clone --depth 1 https://gitee.com/mirrors_kohya-ss/sd-scripts.git "$DS"; }
    fi
  else
    log "clone sd-scripts（main 最新）…"
    git clone --depth 1 https://github.com/kohya-ss/sd-scripts.git "$DS" || {
      log "github clone 失败，试镜像 gitee…"; rm -rf "$DS"; git clone --depth 1 https://gitee.com/mirrors_kohya-ss/sd-scripts.git "$DS"; }
  fi
fi
log "sd-scripts commit: $(git -C "$DS" rev-parse --short HEAD 2>/dev/null || echo unknown)"

# ---- 4. Python 依赖 ----
log "安装 sd-scripts 依赖（含 accelerate/diffusers/transformers 等）…"
$PY -m pip install --no-cache-dir -r "$DS/requirements.txt"

log "安装 onnxruntime（优先 GPU 版）…"
if $PY -c "import onnxruntime" >/dev/null 2>&1; then
  log "onnxruntime 已有: $($PY -c 'import onnxruntime; print(onnxruntime.__version__)')"
else
  $PY -m pip install --no-cache-dir onnxruntime-gpu || $PY -m pip install --no-cache-dir onnxruntime
  $PY -c "import onnxruntime" >/dev/null 2>&1 || $PY -m pip install --no-cache-dir onnxruntime
fi

log "安装流水线额外依赖 requirements.txt…"
$PY -m pip install --no-cache-dir -r "$ROOT/requirements.txt"

# requirements.txt 里 sd-scripts 的 "-e ." 可能没装到 —— 保证 sdxl_train_network 的 library 可 import
$PY -c "import sys; sys.path.insert(0,'$DS'); import library.train_util" 2>/dev/null || $PY -m pip install --no-cache-dir -e "$DS"

log "自检："
$PY - <<PYEOF
import importlib
for m in ["torch","diffusers","transformers","accelerate","peft","omegaconf","onnxruntime","imgutils","spandrel","safetensors"]:
    try:
        mod = importlib.import_module(m)
        print(f"  ✓ {m} {getattr(mod,'__version__','')}")
    except Exception as e:
        print(f"  ✗ {m}: {e!r}  ← 没装上，重跑 bash install.sh 或手动 pip install")
PYEOF
log "install 完成 —— 下一步：bash run_pipeline.sh（或 bash install_autostart.sh 让它开机自跑）"