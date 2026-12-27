#!/usr/bin/env bash
# STEP 4：sd-scripts 训练（v1 主线 14 epoch / v2 续训 2 epoch d_coef=0.6）
# 用法：bash scripts/train.sh v1
#       bash scripts/train.sh v2 <v1的最后一个.safetensors>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a; source "$ROOT/config/pipeline.env"; set +a

STAGE="${1:?usage: train.sh v1|v2 [init_weights]}"
PY="${PYTHON:-python}"
DS="$ROOT/vendor/sd-scripts"
MODEL="$ROOT/models/${BASE_MODEL_FILE}"
CFG="$ROOT/data/04_lora_dataset/dataset.toml"
OUT="$ROOT/data/05_lora_models"
TRIGGER_SAFE="$(printf '%s' "$TRIGGER" | tr -c 'A-Za-z0-9_-' '_')"

[ -f "$DS/sdxl_train_network.py" ] || { echo "[train] 缺 sd-scripts：先跑 bash install.sh"; exit 1; }
[ -f "$MODEL" ] || { echo "[train] 缺底模 $MODEL：先跑 python scripts/fetch_assets.py"; exit 1; }
[ -f "$CFG" ]   || { echo "[train] 缺 $CFG：先跑 python scripts/build_dataset.py"; exit 1; }
mkdir -p "$OUT"

cd "$DS"
export PYTHONPATH="$DS${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

LOSS_ARGS=(--min_snr_gamma "${MIN_SNR_GAMMA:-5}")
if [ "${USE_DEBIASED_LOSS:-0}" = "1" ]; then
  LOSS_ARGS=(--debiased_estimation_loss)
fi
TE_ARGS=(--network_train_unet_only)
if [ "${TRAIN_TEXT_ENCODER:-0}" = "1" ]; then
  # Prodigy 依赖内部自适应缩放 d，所有参数组都应保持 1.0 量级；
  # 传 5e-5 这类小学习率会让 TE 的有效步长掉到极小，等于白训。
  TE_ARGS=(--text_encoder_lr "${TEXT_ENCODER_LR:-1.0}")
fi
GC_ARGS=(--gradient_checkpointing)
if [ "${GRADIENT_CHECKPOINTING:-1}" = "0" ]; then
  GC_ARGS=()
fi
echo "[train] loss: ${LOSS_ARGS[*]} | te: ${TE_ARGS[*]} | gc: ${GC_ARGS[*]:-(off)} | max_token_length=${MAX_TOKEN_LENGTH:-225}"

COMMON=(
  "$DS/sdxl_train_network.py"
  --pretrained_model_name_or_path "$MODEL"
  --dataset_config "$CFG"
  --output_dir "$OUT"
  --save_model_as safetensors
  --save_precision fp16
  --network_module networks.lora
  --network_dim "$LORA_DIM"
  --network_alpha "$LORA_ALPHA"
  "${TE_ARGS[@]}"
  --optimizer_type Prodigy
  --learning_rate 1.0
  --lr_scheduler constant
  --lr_warmup_steps 0
  "${LOSS_ARGS[@]}"
  --noise_offset 0.03
  --mixed_precision bf16
  "${GC_ARGS[@]}"
  --sdpa
  --max_token_length "${MAX_TOKEN_LENGTH:-225}"
  --seed "$SEED"
  --max_data_loader_n_workers 2
  --persistent_data_loader_workers
  --save_state
  --log_config
)
if [ "${CACHE_LATENTS:-1}" = "1" ]; then COMMON+=(--cache_latents_to_disk); fi

OPT_V1=(--optimizer_args "decouple=True" "weight_decay=0.01" "d_coef=$D_COEF" "use_bias_correction=True" "safeguard_warmup=True")
OPT_V2=(--optimizer_args "decouple=True" "weight_decay=0.01" "d_coef=$CONTINUE_D_COEF" "use_bias_correction=True" "safeguard_warmup=True")

case "$STAGE" in
  v1)
    echo "[train] v1: ${TRAIN_EPOCHS} epochs, save_every=${TRAIN_SAVE_EVERY}, d_coef=${D_COEF}, dim=${LORA_DIM}, bs=${BATCH_SIZE}"
    exec accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 \
      "${COMMON[@]}" "${OPT_V1[@]}" \
      --output_name "${TRIGGER_SAFE}_v1" \
      --max_train_epochs "$TRAIN_EPOCHS" \
      --save_every_n_epochs "$TRAIN_SAVE_EVERY"
    ;;
  v2)
    INIT="${2:?usage: train.sh v2 <v1的最后一个.safetensors>}"
    [ -f "$INIT" ] || { echo "[train] init 权重不存在：$INIT"; exit 1; }
    STATE_DIR="$OUT/${TRIGGER_SAFE}_v1-state"
    V2_ARGS=()
    V2_MAX_EPOCHS="$CONTINUE_EPOCHS"
    if [ -d "$STATE_DIR" ] && [ -n "$(ls -A "$STATE_DIR" 2>/dev/null)" ]; then
      # v1 的 state 含 Prodigy 的 d 估计、优化器/调度器/RNG；resume 时
      # max_train_epochs 必须填「v1 总轮数 + v2 追加轮数」，而不是只填追加轮数。
      V2_ARGS=(--resume "$STATE_DIR")
      V2_MAX_EPOCHS=$((TRAIN_EPOCHS + CONTINUE_EPOCHS))
      echo "[train] v2 resume: state=$STATE_DIR, total max_train_epochs=$V2_MAX_EPOCHS"
    else
      V2_ARGS=(--network_weights "$INIT")
      echo "[train] WARN: 未找到 v1 state 目录 $STATE_DIR；v2 仅用 --network_weights 加载权重，无法恢复 Prodigy 优化器状态"
    fi
    echo "[train] v2 续训: init=$INIT, 追加 ${CONTINUE_EPOCHS} epochs, d_coef=${CONTINUE_D_COEF}"
    exec accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 \
      "${COMMON[@]}" "${OPT_V2[@]}" \
      "${V2_ARGS[@]}" \
      --output_name "${TRIGGER_SAFE}_v2" \
      --max_train_epochs "$V2_MAX_EPOCHS" \
      --save_every_n_epochs 1
    ;;
  *)
    echo "usage: train.sh v1|v2 [init_weights]"; exit 2 ;;
esac