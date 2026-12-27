#!/usr/bin/env bash
# Create a LUKS2 + ext4 sparse image from a directory and copy the directory inside.
# Run inside WSL/Linux where sudo cryptsetup/losetup work.
# Usage:
#   bash scripts/make_luks_vault.sh <src_dir> <vault_img> <size_mb> <password_file>
# Example:
#   bash scripts/make_luks_vault.sh data/pixiv_8968_originals upload_staging/tsukiyo_pixiv_supplement_luks.img 128 data/.state/encrypted_archive_password.txt
# The password file content is passed via stdin (never printed). It is used as the LUKS passphrase.
# Refuses to overwrite an existing vault image.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

if [[ "$#" -ne 4 ]]; then
  echo "usage: make_luks_vault.sh <src_dir> <vault_img> <size_mb> <password_file>" >&2
  exit 2
fi
SRC_DIR="$1"
VAULT_IMG="$2"
SIZE_MB="$3"
PASS_FILE="$4"

if [[ ! -d "$SRC_DIR" ]]; then echo "[luks] missing source dir: $SRC_DIR" >&2; exit 2; fi
if [[ ! -f "$PASS_FILE" ]]; then echo "[luks] missing password file: $PASS_FILE" >&2; exit 2; fi
if [[ -e "$VAULT_IMG" ]]; then echo "[luks] refusing to overwrite existing image: $VAULT_IMG" >&2; exit 2; fi
if ! [[ "$SIZE_MB" =~ ^[0-9]+$ ]] || [[ "$SIZE_MB" -lt 32 ]]; then echo "[luks] size_mb must be an integer >= 32" >&2; exit 2; fi

mkdir -p "$(dirname "$VAULT_IMG")"
SRC_BYTES="$(du -sb "$SRC_DIR" | awk '{print $1}')"
SRC_FILES="$(find "$SRC_DIR" -type f | wc -l | tr -d ' ')"
CAP_BYTES=$(( SIZE_MB * 1024 * 1024 ))
if (( SRC_BYTES > CAP_BYTES * 85 / 100 )); then
  echo "[luks] source is too large for ${SIZE_MB}MB vault (${SRC_BYTES} bytes > 85% of capacity)" >&2
  exit 2
fi

MAP_NAME="tsukiyo_vault_$$"
MNT_DIR="/tmp/${MAP_NAME}"
PW="$(cat "$PASS_FILE")"
if [[ -z "$PW" ]]; then echo "[luks] empty password file" >&2; exit 2; fi

cleanup() {
  set +e
  if mountpoint -q "$MNT_DIR" 2>/dev/null; then sudo umount "$MNT_DIR"; fi
  if [[ -e "/dev/mapper/$MAP_NAME" ]]; then printf '%s' "$PW" | sudo cryptsetup close "$MAP_NAME" >/dev/null 2>&1 || sudo cryptsetup close "$MAP_NAME" >/dev/null 2>&1; fi
  sudo rmdir "$MNT_DIR" 2>/dev/null || true
}
trap cleanup EXIT

echo "[luks] creating sparse ${SIZE_MB}MB image: $VAULT_IMG"
truncate -s "${SIZE_MB}M" "$VAULT_IMG"

echo "[luks] luksFormat (LUKS2, passphrase from file via stdin)"
printf '%s' "$PW" | sudo cryptsetup luksFormat --type luks2 --batch-mode --key-file - "$VAULT_IMG"

echo "[luks] opening + creating ext4"
printf '%s' "$PW" | sudo cryptsetup open --key-file - "$VAULT_IMG" "$MAP_NAME"
sudo mkfs.ext4 -q -F -E lazy_itable_init=1,lazy_journal_init=1 "/dev/mapper/$MAP_NAME"
sudo mkdir -p "$MNT_DIR"
sudo mount "/dev/mapper/$MAP_NAME" "$MNT_DIR"
sudo cp -a "$SRC_DIR"/. "$MNT_DIR"/
sync

DST_FILES="$(sudo find "$MNT_DIR" -type f | wc -l | tr -d ' ')"
DST_BYTES="$(sudo du -sb "$MNT_DIR" | awk '{print $1}')"
echo "[luks] files in vault: $DST_FILES (source: $SRC_FILES); bytes: $DST_BYTES (source: $SRC_BYTES)"
if [[ "$DST_FILES" -ne "$SRC_FILES" ]]; then
  echo "[luks] ERROR: file count mismatch after copy" >&2
  exit 1
fi
if (( DST_BYTES < SRC_BYTES )); then
  echo "[luks] ERROR: copied bytes smaller than source" >&2
  exit 1
fi
sudo df -h "$MNT_DIR"

sync
sudo umount "$MNT_DIR"
sudo rmdir "$MNT_DIR"
printf '%s' "$PW" | sudo cryptsetup close "$MAP_NAME"
trap - EXIT

echo "[luks] passphrase test:"
printf '%s' "$PW" | sudo cryptsetup open --test-passphrase --key-file - "$VAULT_IMG" && echo "[luks] passphrase OK"

ls -lh "$VAULT_IMG"
du -h "$VAULT_IMG"
echo "[luks] DONE $VAULT_IMG"