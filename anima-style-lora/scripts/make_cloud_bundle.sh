#!/usr/bin/env bash
# Rebuild the small code/config/README bundle uploaded to AutoDL file storage.
# It intentionally EXCLUDES datasets, images, models, outputs, vendor, staging and state files.
# The dataset is uploaded separately as tsukiyo_dataset_encrypted.7z (decrypt only on the instance).
#
# Usage:
#   bash scripts/make_cloud_bundle.sh [output.tar.gz]
# Default output: upload_staging/anima_train_bundle.tar.gz
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

OUT="${1:-$PROJECT_DIR/upload_staging/anima_train_bundle.tar.gz}"
mkdir -p "$(dirname "$OUT")"
TMP="$OUT.tmp.$$"
trap 'rm -f -- "$TMP"' EXIT

tar -czf "$TMP" \
  --exclude='*.pyc' \
  --exclude='__pycache__' \
  scripts \
  configs \
  docs \
  data/training/dataset.toml \
  README.md \
  FROM_SCRATCH.md \
  .gitignore
mv -f -- "$TMP" "$OUT"
trap - EXIT

echo "[bundle] wrote $OUT"
if command -v sha256sum >/dev/null 2>&1; then
  echo "[bundle] sha256: $(sha256sum "$OUT" | awk '{print $1}')"
  echo "[bundle] bytes:  $(stat -c%s "$OUT")"
fi