#!/usr/bin/env bash
# Train the tsukiyo_style Anima 2B LoRA with kohya-ss/sd-scripts anima_train_network.py
# Run from the project root (or anywhere): bash scripts/train_anima_lora.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

if [[ ! -f "$PROJECT_DIR/configs/train.env" ]]; then
  echo "[train] missing configs/train.env" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$PROJECT_DIR/configs/train.env"

SD_SCRIPTS_DIR="${SD_SCRIPTS_DIR:-$PROJECT_DIR/vendor/sd-scripts}"
TRAIN_SCRIPT="$SD_SCRIPTS_DIR/anima_train_network.py"

fail=0
for f in "$TRAIN_SCRIPT" "$BASE_MODEL" "$QWEN3" "$VAE" "$DATASET_CONFIG"; do
  if [[ ! -f "$f" ]]; then echo "[train] missing: $f" >&2; fail=1; fi
done
if [[ ! -d "$PROJECT_DIR/data/01_dataset" ]]; then echo "[train] missing dataset dir: $PROJECT_DIR/data/01_dataset" >&2; fail=1; fi
# exact file check must run from project root for dataset.toml's relative image_dir
if [[ -f "$DATASET_CONFIG" ]]; then
  while IFS= read -r d; do
    [[ -z "$d" ]] && continue
    if [[ ! -d "$PROJECT_DIR/$d" ]]; then echo "[train] dataset.toml image_dir not found from project root: $d" >&2; fail=1; fi
  done < <(sed -n 's/^[[:space:]]*image_dir[[:space:]]*=[[:space:]]*"\(.*\)".*/\1/p' "$DATASET_CONFIG")
fi
[[ "$fail" -eq 0 ]] || exit 2

if [[ "${SKIP_VERIFY:-0}" != "1" ]]; then
  "${PYTHON_BIN:-python}" "$PROJECT_DIR/scripts/verify_assets.py" --dataset-only || {
    echo "[train] preflight failed; run 'python scripts/verify_assets.py' for details (or SKIP_VERIFY=1 to bypass dataset check)" >&2
    exit 3
  }
fi

mkdir -p "$OUTPUT_DIR"
echo "[train] project=$PROJECT_DIR"
echo "[train] base=$BASE_MODEL"
echo "[train] dataset=$DATASET_CONFIG"
echo "[train] output=$OUTPUT_DIR/${OUTPUT_NAME}.safetensors (checkpoints every ${SAVE_EVERY_N_EPOCHS} epoch(s), max ${MAX_TRAIN_EPOCHS} epochs)"
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader || true

ARGS=(
  --pretrained_model_name_or_path "$BASE_MODEL"
  --qwen3 "$QWEN3"
  --vae "$VAE"
  --dataset_config "$DATASET_CONFIG"
  --output_dir "$OUTPUT_DIR"
  --output_name "$OUTPUT_NAME"
  --save_model_as safetensors
  --network_module networks.lora_anima
  --network_dim "$NETWORK_DIM"
  --network_alpha "$NETWORK_ALPHA"
  --network_train_unet_only
  --learning_rate "$LEARNING_RATE"
  --optimizer_type "$OPTIMIZER_TYPE"
  --lr_scheduler "$LR_SCHEDULER"
  --timestep_sampling sigmoid
  --discrete_flow_shift 1.0
  --max_train_epochs "$MAX_TRAIN_EPOCHS"
  --save_every_n_epochs "$SAVE_EVERY_N_EPOCHS"
  --mixed_precision "$MIXED_PRECISION"
  --gradient_checkpointing
  --cache_latents
  --cache_latents_to_disk
  --cache_text_encoder_outputs
  --cache_text_encoder_outputs_to_disk
  --vae_chunk_size 64
  --vae_disable_cache
  --attn_mode "$ATTN_MODE"
  --seed "$SEED"
  --max_data_loader_n_workers "$MAX_DATA_LOADER_N_WORKERS"
  --persistent_data_loader_workers
)
[[ "${SAVE_STATE:-0}" == "1" ]] && ARGS+=(--save_state)
if [[ -n "${SAVE_PRECISION:-}" ]]; then
  ARGS+=(--save_precision "$SAVE_PRECISION")
fi
[[ "$QWEN_IMAGE_VAE_2D" == "1" ]] && ARGS+=(--qwen_image_vae_2d)
if [[ "$GRADIENT_CHECKPOINTING_SKIP_BLOCKS" =~ ^[0-9]+$ ]] && [[ "$GRADIENT_CHECKPOINTING_SKIP_BLOCKS" -gt 0 ]]; then
  ARGS+=(--gradient_checkpointing_skip_blocks "$GRADIENT_CHECKPOINTING_SKIP_BLOCKS")
fi
if [[ "$BLOCKS_TO_SWAP" =~ ^[0-9]+$ ]] && [[ "$BLOCKS_TO_SWAP" -gt 0 ]]; then
  ARGS+=(--blocks_to_swap "$BLOCKS_TO_SWAP")
fi
if [[ -n "${RESUME:-}" ]]; then
  if [[ -d "$RESUME" ]]; then
    ARGS+=(--resume "$RESUME")
  else
    echo "[train] RESUME set but not a directory: $RESUME" >&2
    exit 4
  fi
fi
# For epoch-by-epoch runs: sd-scripts resets global_step each invocation, so its
# train_state.json current_step is not cumulative; explicitly fix the epoch index.
if [[ -n "${INITIAL_EPOCH:-}" ]]; then
  ARGS+=(--initial_epoch "$INITIAL_EPOCH")
fi

echo "[train] launching: ${PYTHON_BIN:-python} -m accelerate.commands.launch --num_processes 1 --num_machines 1 --num_cpu_threads_per_process 1 $TRAIN_SCRIPT ${ARGS[*]}"
PYTHONUNBUFFERED=1 "${PYTHON_BIN:-python}" -m accelerate.commands.launch \
  --num_processes 1 --num_machines 1 --num_cpu_threads_per_process 1 \
  "$TRAIN_SCRIPT" "${ARGS[@]}"
FINAL_LORA="$OUTPUT_DIR/${OUTPUT_NAME}.safetensors"
STATE_DIR_OUT="$OUTPUT_DIR/${OUTPUT_NAME}-state"
EXPECTED_EPOCH="$MAX_TRAIN_EPOCHS"
if [[ ! -f "$FINAL_LORA" ]]; then
  echo "[train] ERROR: final LoRA not found after training: $FINAL_LORA" >&2
  exit 5
fi
if ! "${PYTHON_BIN:-python}" "$PROJECT_DIR/scripts/check_epoch_artifact.py" checkpoint "$FINAL_LORA" --epoch "$EXPECTED_EPOCH"; then
  echo "[train] ERROR: final LoRA is invalid or epoch mismatch: $FINAL_LORA (expected epoch $EXPECTED_EPOCH)" >&2
  exit 6
fi
if [[ "${SAVE_STATE:-0}" == "1" ]]; then
  STATE_EPOCH_GOT="$("${PYTHON_BIN:-python}" "$PROJECT_DIR/scripts/check_epoch_artifact.py" state "$STATE_DIR_OUT" 2>/dev/null || true)"
  if [[ "$STATE_EPOCH_GOT" != "$EXPECTED_EPOCH" ]]; then
    echo "[train] ERROR: training state invalid/incomplete or epoch mismatch after epoch $EXPECTED_EPOCH (got=${STATE_EPOCH_GOT:-invalid}): $STATE_DIR_OUT" >&2
    # Do not let a stale FINAL_LORA make the orchestrator accept this epoch:
    # quarantine it so the next run retrains epoch $EXPECTED_EPOCH from the state backup.
    mv -f -- "$FINAL_LORA" "${FINAL_LORA}.badstate.$$" || true
    exit 8
  fi
fi
# Flush trained weights and accelerate state before the orchestrator marks this epoch done.
sync || true
echo "[train] finished. LoRA: $FINAL_LORA"
# sd-scripts does not save a numbered checkpoint for the final epoch (only the
# unsuffixed last checkpoint); snapshot it atomically so resume can find it.
if [[ "${SNAPSHOT_EPOCH_CKPT:-0}" == "1" && -f "$FINAL_LORA" ]]; then
  EPOCH_NUM="$EXPECTED_EPOCH"
  EPOCH_CKPT="$OUTPUT_DIR/$(printf '%s-%06d.safetensors' "$OUTPUT_NAME" "$EPOCH_NUM")"
  TMP_CKPT="$OUTPUT_DIR/.$(printf '%s-%06d.safetensors' "$OUTPUT_NAME" "$EPOCH_NUM").tmp.$$"
  cp -f -- "$FINAL_LORA" "$TMP_CKPT"
  mv -f -- "$TMP_CKPT" "$EPOCH_CKPT"
  sync "$EPOCH_CKPT" 2>/dev/null || sync || true
  if ! "${PYTHON_BIN:-python}" "$PROJECT_DIR/scripts/check_epoch_artifact.py" checkpoint "$EPOCH_CKPT" --epoch "$EPOCH_NUM"; then
    echo "[train] ERROR: snapshot validation failed: $EPOCH_CKPT" >&2
    rm -f -- "$EPOCH_CKPT"
    exit 7
  fi
  echo "[train] epoch snapshot: $EPOCH_CKPT"
fi