#!/usr/bin/env bash
# Copy training outputs from local data disk to AutoDL durable file storage.
# Never deletes files at the destination; safe to run repeatedly (rsync incremental when available).
#
# Usage:
#   bash scripts/autodl_sync_outputs.sh [dest_dir]
# Default dest: ${AUTODL_SYNC_DEST:-/root/autodl-fs/tsukiyo_outputs}
# Note: file storage is a network disk; per official docs large-file bandwidth is ~100MB/s and
#       many small files are slow, so this script is intentionally a plain mirror (no delete).
#       Training state dirs (*-state, *-state.prev, *-state.stale) stay on the local data disk
#       by default: they are only needed for resume on the same instance and would otherwise
#       blow the 20GB free file-storage quota during the 32/64/128 rank sweep.
#       Set AUTODL_SYNC_STATES=1 only if you intentionally want state dirs mirrored.
#       LoRA *.safetensors stay off file storage when AUTODL_SYNC_LORAS=0 (default in the
#       AutoDL wrapper when HF_UPLOAD_LORA=1): they are uploaded to HuggingFace instead.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/autodl_env.sh"
SRC="$PROJECT_DIR/outputs"
AUTODL_FS_DIR="${AUTODL_FS_DIR:-/root/autodl-fs}"
DEST="${1:-${AUTODL_SYNC_DEST:-${AUTODL_FS_SYNC_DIR:-$AUTODL_FS_DIR/tsukiyo_outputs}}}"

if [[ ! -d "$SRC" ]]; then
  echo "[sync] ERROR: outputs directory not found: $SRC" >&2
  exit 2
fi
if [[ -z "$DEST" ]]; then
  echo "[sync] ERROR: empty destination" >&2
  exit 2
fi

# On AutoDL, never let an unmounted file storage silently create a directory on the 30GB system disk.
if [[ "$DEST" == "$AUTODL_FS_DIR" || "$DEST" == "$AUTODL_FS_DIR"/* ]]; then
  if ! autodl_fs_mounted "$AUTODL_FS_DIR"; then
    echo "[sync] ERROR: $AUTODL_FS_DIR is not a mounted directory (file storage unavailable); refusing to write to system disk." >&2
    exit 3
  fi
fi

mkdir -p -- "$DEST"
echo "[sync] $SRC -> $DEST"

EXCLUDES=(
  "--exclude=*.part"
  "--exclude=*.tmp.*"
  "--exclude=*.tmp"
  "--exclude=*.old.*"
  "--exclude=*.stale"
  "--exclude=*.badstate.*"
  "--exclude=.run_epoch_comparison.lock"
)
if [[ "${AUTODL_SYNC_STATES:-0}" != "1" ]]; then
  EXCLUDES+=(
    "--exclude=*-state"
    "--exclude=*-state.prev"
    "--exclude=*-state.stale"
  )
fi
if [[ "${AUTODL_SYNC_LORAS:-1}" != "1" ]]; then
  EXCLUDES+=("--exclude=*.safetensors")
  echo "[sync] LoRA *.safetensors excluded from file storage (HF upload owns LoRA backups)"
fi

# Hard quota guard: never let the file-storage mirror push the whole /root/autodl-fs
# over its 20GB free allowance. The estimate is conservative (no-delete destination,
# state dirs excluded by default); set AUTODL_FS_BUDGET_GB=0 to disable.
BUDGET_GB="${AUTODL_FS_BUDGET_GB:-19}"
if [[ "$BUDGET_GB" =~ ^[0-9]+([.][0-9]+)?$ ]] && command -v du >/dev/null 2>&1; then
  if [[ "$DEST" == "$AUTODL_FS_DIR" || "$DEST" == "$AUTODL_FS_DIR"/* ]] && [[ -d "$AUTODL_FS_DIR" ]]; then
    DU_EXCLUDES=(
      "--exclude=*.part"
      "--exclude=*.tmp.*"
      "--exclude=*.tmp"
      "--exclude=*.old.*"
      "--exclude=*.stale"
      "--exclude=*.badstate.*"
      "--exclude=.run_epoch_comparison.lock"
    )
    if [[ "${AUTODL_SYNC_STATES:-0}" != "1" ]]; then
      DU_EXCLUDES+=(
        "--exclude=*-state"
        "--exclude=*-state.prev"
        "--exclude=*-state.stale"
      )
    fi
    if [[ "${AUTODL_SYNC_LORAS:-1}" != "1" ]]; then
      DU_EXCLUDES+=("--exclude=*.safetensors")
    fi
    sync_bytes="$(du -sb "${DU_EXCLUDES[@]}" "$SRC" 2>/dev/null | awk '{print $1; exit}')"
    fs_bytes="$(du -sb "$AUTODL_FS_DIR" 2>/dev/null | awk '{print $1; exit}')"
    dest_bytes="$(du -sb "$DEST" 2>/dev/null | awk '{print $1; exit}')"
    sync_bytes="${sync_bytes:-0}"
    fs_bytes="${fs_bytes:-0}"
    dest_bytes="${dest_bytes:-0}"
    other_bytes=$((fs_bytes - dest_bytes))
    (( other_bytes < 0 )) && other_bytes=0
    dest_final=$(( dest_bytes > sync_bytes ? dest_bytes : sync_bytes ))
    projected=$(( other_bytes + dest_final ))
    limit_bytes="$(awk -v g="$BUDGET_GB" 'BEGIN { printf "%.0f", g * 1000000000 }')"
    echo "[sync] quota check: fs=$fs_bytes bytes, dest=$dest_bytes bytes, mirror_source=$sync_bytes bytes, projected=$projected bytes, limit=${BUDGET_GB}GB"
    if (( projected > limit_bytes )); then
      echo "[sync] ERROR: projected file-storage usage $projected bytes exceeds ${BUDGET_GB}GB budget (set AUTODL_FS_BUDGET_GB to override, or clean old outputs)" >&2
      exit 12
    fi
  fi
fi

if command -v rsync >/dev/null 2>&1; then
  rsync -a --partial "${EXCLUDES[@]}" "$SRC"/ "$DEST"/
else
  tar -C "$SRC" "${EXCLUDES[@]}" -cf - . | tar -C "$DEST" -xf -
fi

size="$(du -sh "$DEST" 2>/dev/null | awk '{print $1}' || true)"
echo "[sync] done; destination size: ${size:-unknown}"