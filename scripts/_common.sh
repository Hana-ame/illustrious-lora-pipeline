#!/usr/bin/env bash
# AutoDL 工作流 V4 公共加载器与内置默认值
# 用户只需编辑 configs/workflow.conf 的 3 行必填项，其余全部默认就绪且锁在 /root/autodl-tmp/

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -n "${TRAIN_ENV_PATH:-}" && -f "${TRAIN_ENV_PATH}" ]]; then
  # shellcheck disable=SC1090
  source "${TRAIN_ENV_PATH}"
elif [[ -f "${REPO_DIR}/configs/workflow.conf" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_DIR}/configs/workflow.conf"
else
  echo "[ERROR] 找不到 configs/workflow.conf" >&2
  exit 1
fi

# --- 极简配置字段映射（兼容旧变量名） ---
export PROJECT_NAME="${PROJECT:-${PROJECT_NAME:-CHANGE_ME_PROJECT}}"
export TRIGGER_WORD="${TRIGGER-${TRIGGER_WORD-CHANGE_ME_TRIGGER}}"
export DATASET_SOURCE_PATH="${DATASET:-${DATASET_SOURCE_PATH:-CHANGE_ME_DATASET}}"
export DEFAULT_RANK="${RANK:-${DEFAULT_RANK:-32}}"
export LORA_PREFIX="${LORA_PREFIX:-${PROJECT_NAME}_anima_v4}"
export EXPECTED_IMAGE_COUNT="${EXPECTED_IMAGE_COUNT:-0}"

# --- 本地隔离根目录（除 01 搬运与 08 归档外，全部磁盘 I/O 与缓存锁在 /root/autodl-tmp/） ---
export TMP_BASE="${TMP_BASE:-/root/autodl-tmp}"
export WORK_ROOT="${WORK_ROOT:-${TMP_BASE}/autodl_workflow/${PROJECT_NAME}}"
export DATA_DIR="${DATA_DIR:-${WORK_ROOT}/data/dataset}"
export DATASET_TOML="${DATASET_TOML:-${WORK_ROOT}/data/training/dataset.toml}"
export OUTPUTS_ROOT="${OUTPUTS_ROOT:-${WORK_ROOT}/outputs}"

export TMPDIR="${TMPDIR:-${TMP_BASE}/.tmp}"
export HF_HOME="${HF_HOME:-${TMP_BASE}/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${TMP_BASE}/.cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TMP_BASE}/.cache/triton}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${TMP_BASE}/.cache}"
export LOCK_DIR="${LOCK_DIR:-${TMP_BASE}/.locks}"
export GPU_LOCK_FILE="${GPU_LOCK_FILE:-${LOCK_DIR}/${PROJECT_NAME}_gpu.lock}"
export TRAIN_PGID_FILE="${TRAIN_PGID_FILE:-${LOCK_DIR}/${PROJECT_NAME}_train.pgid}"
export FORCE_PAUSE_FILE="${FORCE_PAUSE_FILE:-${LOCK_DIR}/${PROJECT_NAME}_force_pause}"

# --- 上游 sd-scripts（锁定版本，不魔改上游代码） ---
export SD_SCRIPTS_DIR="${SD_SCRIPTS_DIR:-${TMP_BASE}/sd-scripts}"
export SD_SCRIPTS_REPO="${SD_SCRIPTS_REPO:-https://github.com/kohya-ss/sd-scripts.git}"
export SD_SCRIPTS_BRANCH="${SD_SCRIPTS_BRANCH:-sd3}"
export SD_SCRIPTS_COMMIT="${SD_SCRIPTS_COMMIT:-88ff6b5391e89822d0463df8769591273d0d28b1}"
export PYTHON_BIN="${PYTHON_BIN:-python3}"
export ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"

# --- 底模路径与官方 SHA256（优先复用 /root/autodl-tmp/shared_models，其次 /root/autodl-fs，零软链） ---
export REMOTE_FS_ROOT="${REMOTE_FS_ROOT:-/root/autodl-fs}"
export REMOTE_MODELS_DIR="${REMOTE_MODELS_DIR:-${REMOTE_FS_ROOT}}"
export LOCAL_SHARED_MODELS_DIR="${LOCAL_SHARED_MODELS_DIR:-${TMP_BASE}/shared_models}"
export DIT_MODEL="${DIT_MODEL:-${WORK_ROOT}/models/diffusion_models/anima-base-v1.0.safetensors}"
export TE_MODEL="${TE_MODEL:-${WORK_ROOT}/models/text_encoders/qwen_3_06b_base.safetensors}"
export VAE_MODEL="${VAE_MODEL:-${WORK_ROOT}/models/vae/qwen_image_vae.safetensors}"
export DIT_SHA256="${DIT_SHA256:-bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e}"
export TE_SHA256="${TE_SHA256:-cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba}"
export VAE_SHA256="${VAE_SHA256:-a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f}"

# --- 评测 Prompt 路径（01 步自动渲染触发词） ---
export EVAL_PROMPTS_FILE="${EVAL_PROMPTS_FILE:-${WORK_ROOT}/configs/eval_prompts.txt}"
export EVAL_BASELINE_PROMPTS_FILE="${EVAL_BASELINE_PROMPTS_FILE:-${WORK_ROOT}/configs/eval_baseline_prompts.txt}"
export EVAL_FAST_PROMPTS_FILE="${EVAL_FAST_PROMPTS_FILE:-${WORK_ROOT}/configs/eval_prompts_fast.txt}"
export EVAL_5SEED_PROMPTS_FILE="${EVAL_5SEED_PROMPTS_FILE:-${WORK_ROOT}/configs/eval_prompts_5seed.txt}"
export EVAL_5SEED_BASELINE_PROMPTS_FILE="${EVAL_5SEED_BASELINE_PROMPTS_FILE:-${WORK_ROOT}/configs/eval_baseline_prompts_5seed.txt}"

# --- 训练默认超参 ---
export NUM_REPEATS="${NUM_REPEATS:-12}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export MAX_TRAIN_EPOCHS="${MAX_TRAIN_EPOCHS:-10}"
export SAVE_EVERY_N_EPOCHS="${SAVE_EVERY_N_EPOCHS:-1}"
export LEARNING_RATE="${LEARNING_RATE:-6e-5}"
export LR_SCHEDULER="${LR_SCHEDULER:-constant}"
export LR_WARMUP_RATIO="${LR_WARMUP_RATIO:-0}"
export OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-AdamW8bit}"
export TIMESTEP_SAMPLING="${TIMESTEP_SAMPLING:-sigmoid}"
export DISCRETE_FLOW_SHIFT="${DISCRETE_FLOW_SHIFT:-1.0}"
export MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
export SAVE_PRECISION="${SAVE_PRECISION:-bf16}"
export ATTN_MODE="${ATTN_MODE:-torch}"
export GRADIENT_CHECKPOINTING_SKIP_BLOCKS="${GRADIENT_CHECKPOINTING_SKIP_BLOCKS:-0}"
export RANK32_ALPHA="${RANK32_ALPHA:-32}"
export RANK64_ALPHA="${RANK64_ALPHA:-64}"
export TRAIN_SEED="${TRAIN_SEED:-42}"
export DATA_LOADER_WORKERS="${DATA_LOADER_WORKERS:-2}"

# --- 常驻评测默认超参 ---
export EVAL_WEIGHTS="${EVAL_WEIGHTS:-0.8 1.0 1.2}"
export EVAL_INFER_STEPS="${EVAL_INFER_STEPS:-30}"
export EVAL_GUIDANCE_SCALE="${EVAL_GUIDANCE_SCALE:-4.5}"
export EVAL_FLOW_SHIFT="${EVAL_FLOW_SHIFT:-5.0}"
export EVAL_HEIGHT="${EVAL_HEIGHT:-1216}"
export EVAL_WIDTH="${EVAL_WIDTH:-832}"
export EVAL_INFER_BATCH_SIZE="${EVAL_INFER_BATCH_SIZE:-2}"
export EVAL_LORA_APPLY_MODE="${EVAL_LORA_APPLY_MODE:-merge}"
export EVAL_NEGATIVE_PROMPT="${EVAL_NEGATIVE_PROMPT:-worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration, lowres, bad anatomy, bad hands, text, watermark, signature}"

# --- ComfyUI 24GB 实时共存默认配置（0s 恢复） ---
export COMFYUI_DIR="${COMFYUI_DIR:-${TMP_BASE}/ComfyUI}"
export COMFY_HOST="${COMFY_HOST:-127.0.0.1}"
export COMFY_PORT="${COMFY_PORT:-8188}"
export COMFY_RESERVE_VRAM="${COMFY_RESERVE_VRAM:-11}"
export COMFY_RESUME_DELAY="${COMFY_RESUME_DELAY:-0}"

# --- 归档与默认关机 ---
export HF_REPO_ID="${HF_REPO_ID:-}"
export REMOTE_ARCHIVE_DIR="${REMOTE_ARCHIVE_DIR:-${REMOTE_FS_ROOT}/autodl_workflow_archive/${PROJECT_NAME}}"
export AUTO_SHUTDOWN_DEFAULT="${AUTO_SHUTDOWN_DEFAULT:-1}"
export SHUTDOWN_GRACE_SECONDS="${SHUTDOWN_GRACE_SECONDS:-30}"

mkdir -p "${TMPDIR}" "${HF_HOME}" "${TORCH_HOME}" "${TRITON_CACHE_DIR}" "${XDG_CACHE_HOME}" "${LOCK_DIR}"

log_info()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [INFO]  $*"; }
log_warn()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [WARN]  $*" >&2; }
log_error() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR] $*" >&2; }

check_project_configured() {
  if [[ -z "${PROJECT_NAME:-}" || "${PROJECT_NAME}" == "CHANGE_ME_PROJECT" ]]; then
    log_error "请先在 configs/workflow.conf 设置 PROJECT（当前仍为占位符）！"
    exit 1
  fi
  if [[ "${TRIGGER_WORD:-}" == "CHANGE_ME_TRIGGER" ]]; then
    log_error "请先在 configs/workflow.conf 设置 TRIGGER（不需要触发词请改为空字符串 \"\"）！"
    exit 1
  fi
  if [[ -z "${DATASET_SOURCE_PATH:-}" || "${DATASET_SOURCE_PATH}" == *"CHANGE_ME"* ]]; then
    log_error "请先在 configs/workflow.conf 设置 DATASET（目录 / 压缩包 / 直链URL / hf:user/repo）！"
    exit 1
  fi
}

acquire_gpu_lock() {
  mkdir -p "${LOCK_DIR}"
  exec 9>"${GPU_LOCK_FILE}"
  if ! flock -n 9; then
    log_info "等待全局 GPU 锁释放 (${GPU_LOCK_FILE})..."
    flock 9
  fi
  log_info "已获取全局 GPU 锁 (${GPU_LOCK_FILE})"
}

count_images() {
  local dir="$1"
  if [[ ! -d "${dir}" ]]; then
    echo 0
    return
  fi
  find "${dir}" -maxdepth 1 -type f \( \
    -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.webp" \
  \) | wc -l | tr -d ' '
}

trigger_shutdown() {
  local grace="${SHUTDOWN_GRACE_SECONDS:-30}"
  log_info "全部流程与归档校验已完成，${grace} 秒后自动关机（按 Ctrl+C 可取消）..."
  sleep "${grace}"
  if [[ -x "/usr/bin/shutdown" ]]; then
    /usr/bin/shutdown
  else
    shutdown -h now
  fi
}
