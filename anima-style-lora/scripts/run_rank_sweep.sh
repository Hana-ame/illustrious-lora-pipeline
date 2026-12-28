#!/usr/bin/env bash
# Sequential rank sweep: train + per-epoch sample archive for each rank in RANKS.
# Default: RANKS="32 64 128", EPOCHS=10. Each rank gets alpha=rank and isolated
# output/sample directories, so reruns resume each rank independently:
#   outputs/rank_sweep/rank_32/{lora,samples}/
#   outputs/rank_sweep/rank_64/{lora,samples}/
#   outputs/rank_sweep/rank_128/{lora,samples}/
# Override examples:
#   RANKS="32" EPOCHS=10 bash scripts/run_rank_sweep.sh
#   RANKS="64 128" bash scripts/run_rank_sweep.sh        # continue after rank 32
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
# shellcheck disable=SC1091
source "$PROJECT_DIR/configs/train.env"

EPOCHS="${EPOCHS:-10}"
export EPOCHS
RANKS="${RANKS:-32 64 128}"
RANKS="${RANKS//,/ }"
read -r -a RANK_ARR <<< "$RANKS"
if [[ "${#RANK_ARR[@]}" -eq 0 ]]; then
  echo "[rank-sweep] ERROR: RANKS is empty" >&2
  exit 2
fi

declare -A SEEN_RANKS=()
for rank in "${RANK_ARR[@]}"; do
  if [[ ! "$rank" =~ ^[1-9][0-9]*$ ]]; then
    echo "[rank-sweep] ERROR: invalid rank '$rank' in RANKS='$RANKS' (expected positive integers)" >&2
    exit 2
  fi
  if [[ -n "${SEEN_RANKS[$rank]:-}" ]]; then
    echo "[rank-sweep] ERROR: duplicate rank '$rank' in RANKS='$RANKS'" >&2
    exit 2
  fi
  SEEN_RANKS[$rank]=1
done

BASE_OUTPUT_NAME="${OUTPUT_NAME}"
for rank in "${RANK_ARR[@]}"; do
  rank_root="$PROJECT_DIR/outputs/rank_sweep/rank_${rank}"
  echo "[rank-sweep] ===== rank=${rank} alpha=${rank} lr=${LEARNING_RATE} epochs=${EPOCHS} ====="
  echo "[rank-sweep] dir=$rank_root output_name=${BASE_OUTPUT_NAME}_r${rank}"
  NETWORK_DIM="$rank" \
  NETWORK_ALPHA="$rank" \
  OUTPUT_DIR="$rank_root/lora" \
  OUTPUT_NAME="${BASE_OUTPUT_NAME}_r${rank}" \
  SAMPLES_ROOT="$rank_root/samples" \
    bash "$SCRIPT_DIR/run_epoch_comparison.sh"
  echo "[rank-sweep] ===== rank=${rank} complete ====="
done

echo "[rank-sweep] all requested ranks complete: $RANKS"