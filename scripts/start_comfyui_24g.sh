#!/usr/bin/env bash
# ==============================================================================
# start_comfyui_24g.sh
# AutoDL 24GB 显存共存版 ComfyUI 启动脚本（所有输出/临时目录强制落在 /root/autodl-tmp）
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

EXTRA_YAML="${WORK_ROOT}/configs/comfy_extra_model_paths.yaml"
COMFY_TEMP="${TMPDIR}/comfy_temp"
COMFY_OUT="${WORK_ROOT}/comfy_outputs"
mkdir -p "${COMFY_TEMP}" "${COMFY_OUT}"

if [[ ! -f "${COMFYUI_DIR}/main.py" ]]; then
  log_error "找不到 ComfyUI: ${COMFYUI_DIR}/main.py（请在 configs/workflow.conf 或环境变量中设置 COMFYUI_DIR）"
  exit 1
fi
if [[ ! -f "${EXTRA_YAML}" ]]; then
  log_error "请先运行 bash scripts/01_stage_to_tmp.sh 生成 ${EXTRA_YAML}"
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
log_info "启动 ComfyUI (24GB 共存: --lowvram --reserve-vram ${COMFY_RESERVE_VRAM}, 端口 ${COMFY_PORT})"
exec "${PYTHON_BIN}" "${COMFYUI_DIR}/main.py" \
  --listen 0.0.0.0 \
  --port "${COMFY_PORT}" \
  --lowvram \
  --reserve-vram "${COMFY_RESERVE_VRAM}" \
  --output-directory "${COMFY_OUT}" \
  --temp-directory "${COMFY_TEMP}" \
  --extra-model-paths-config "${EXTRA_YAML}" \
  "$@"
