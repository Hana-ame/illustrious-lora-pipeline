#!/usr/bin/env bash
# Copy training outputs from local data disk to AutoDL durable file storage.
# Never deletes files at the destination; safe to run repeatedly (rsync incremental when available).
#
# Usage:
#   bash scripts/autodl_sync_outputs.sh [dest_dir]
# Default dest: ${AUTODL_SYNC_DEST:-/root/autodl-fs/tsukiyo_outputs}
# Note: file storage is a network disk; per official docs large-file bandwidth is ~100MB/s and
#       many small files are slow, so this script is intentionally a plain mirror (no delete).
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

if command -v rsync >/dev/null 2>&1; then
  rsync -a --partial \
    --exclude '*.part' \
    --exclude '*.tmp.*' \
    --exclude '*.tmp' \
    --exclude '*.old.*' \
    --exclude '*.stale' \
    --exclude '*.badstate.*' \
    --exclude '.run_epoch_comparison.lock' \
    "$SRC"/ "$DEST"/
else
  tar -C "$SRC" \
    --exclude='*.part' \
    --exclude='*.tmp.*' \
    --exclude='*.tmp' \
    --exclude='*.old.*' \
    --exclude='*.stale' \
    --exclude='*.badstate.*' \
    --exclude='.run_epoch_comparison.lock' \
    -cf - . | tar -C "$DEST" -xf -
fi

size="$(du -sh "$DEST" 2>/dev/null | awk '{print $1}' || true)"
echo "[sync] done; destination size: ${size:-unknown}"