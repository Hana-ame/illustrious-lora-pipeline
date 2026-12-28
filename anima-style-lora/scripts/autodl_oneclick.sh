#!/usr/bin/env bash
# AutoDL one-script launcher for Anima 2B Tsukiyo LoRA.
#
# Intended flow on a fresh AutoDL instance (local data disk is wiped on release):
#   1) git clone https://github.com/Hana-ame/illustrious-lora-pipeline.git /root/autodl-tmp/tsukiyo_run
#   2) bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
# Or let this script clone for you (if run from a downloaded copy):
#   AUTODL_REPO_DIR=/root/autodl-tmp/tsukiyo_run bash autodl_oneclick.sh
#
# It performs: locate/clone repo -> decrypt dataset archive from /root/autodl-fs
# into local disk -> cloud_bootstrap.sh (copy models from file storage when
# present, otherwise download from hf-mirror) -> start training wrapper.
#
# Common overrides:
#   RANKS="32 64 128" (default: sequential rank sweep, alpha=rank, lr=2e-5) / RANKS=32 (single rank)
#   EPOCHS=10 (default: full 0-10 run per rank with per-epoch sample archive) / EPOCHS=1 (optional smoke test)
#   HF_UPLOAD_LORA=1 (default): upload every LoRA checkpoint to HF_LORA_REPO as soon as it is ready;
#     token comes from runtime HF_TOKEN / HF_TOKEN_FILE / HF_HOME token storage (never in repo).
#     LoRAs are excluded from the 20GB /root/autodl-fs mirror; set HF_UPLOAD_LORA=0 to disable.
#   HF_LORA_REPO=Hana-ame/anima-tsukiyo-lora, HF_LORA_PRIVATE=1 (default)
#   AUTO_SHUTDOWN=1 AUTO_SHUTDOWN_ON_ERROR=1
#   AUTODL_USE_TURBO=1 (default) sources /etc/network_turbo before clone/update; 0 disables
#   DATASET_7Z_PASSWORD=... or DATASET_7Z_PASSWORD_FILE=... (otherwise prompt securely)
#   AUTODL_SKIP_TRAIN=1 (bootstrap only), AUTODL_UPDATE_REPO=1, AUTODL_REPO_DIR=...
set -euo pipefail

REPO_URL="${AUTODL_REPO_URL:-https://github.com/Hana-ame/illustrious-lora-pipeline.git}"
REPO_BRANCH="${AUTODL_REPO_BRANCH:-main}"
DEFAULT_REPO_DIR="/root/autodl-tmp/tsukiyo_run"
NETWORK_TURBO_FILE="${AUTODL_NETWORK_TURBO_FILE:-/etc/network_turbo}"
AUTODL_TURBO_LOADED=0

# AutoDL official docs (学术资源加速): source /etc/network_turbo before GitHub/HuggingFace
# access; unset http_proxy/https_proxy afterwards (the proxy can affect normal traffic).
autodl_turbo_on() {
  [[ "${AUTODL_USE_TURBO:-1}" == "1" ]] || return 0
  [[ -f "$NETWORK_TURBO_FILE" ]] || return 0
  # shellcheck disable=SC1090
  if source "$NETWORK_TURBO_FILE"; then
    AUTODL_TURBO_LOADED=1
    echo "[oneclick] sourced $NETWORK_TURBO_FILE (AutoDL academic proxy for GitHub/HuggingFace)"
  else
    echo "[oneclick] WARN: failed to source $NETWORK_TURBO_FILE; continuing without academic proxy" >&2
  fi
}

autodl_turbo_off() {
  if [[ "${AUTODL_TURBO_LOADED:-0}" == "1" ]]; then
    unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY no_proxy NO_PROXY || true
    AUTODL_TURBO_LOADED=0
    echo "[oneclick] unset academic proxy env after GitHub operations"
  fi
}

# If this script is executed from an existing checkout, reuse that checkout;
# otherwise use the default local-disk location and clone if needed.
SELF_PATH="${BASH_SOURCE[0]:-}"
SELF_REPO_DIR=""
if [[ -n "$SELF_PATH" && -f "$SELF_PATH" ]]; then
  SELF_DIR="$(cd "$(dirname "$SELF_PATH")" && pwd)"
  if [[ -f "$SELF_DIR/cloud_bootstrap.sh" && -f "$SELF_DIR/autodl_env.sh" ]]; then
    SELF_PROJECT_DIR="$(cd "$SELF_DIR/.." && pwd)"
    SELF_REPO_DIR="$(cd "$SELF_PROJECT_DIR/.." && pwd)"
  fi
fi

if [[ -n "${AUTODL_REPO_DIR:-}" ]]; then
  REPO_DIR="$AUTODL_REPO_DIR"
elif [[ -n "$SELF_REPO_DIR" && -f "$SELF_REPO_DIR/anima-style-lora/scripts/autodl_oneclick.sh" ]]; then
  REPO_DIR="$SELF_REPO_DIR"
else
  REPO_DIR="$DEFAULT_REPO_DIR"
fi

# Keep code on the local data disk on real AutoDL; never run from network storage or the 30GB system disk.
if [[ "${AUTODL_ALLOW_NON_LOCAL:-0}" != "1" && -d /root/autodl-tmp ]]; then
  case "$REPO_DIR" in
    /root/autodl-tmp/*) ;;
    *)
      echo "[oneclick] ERROR: REPO_DIR must be under /root/autodl-tmp on AutoDL (got $REPO_DIR)." >&2
      exit 3
      ;;
  esac
fi

if [[ ! -f "$REPO_DIR/anima-style-lora/scripts/autodl_oneclick.sh" ]]; then
  if [[ -d "$REPO_DIR" && -n "$(ls -A "$REPO_DIR" 2>/dev/null || true)" ]]; then
    echo "[oneclick] ERROR: $REPO_DIR exists but is not the expected repository." >&2
    echo "[oneclick] Set AUTODL_REPO_DIR to an empty/new path or move the existing directory aside." >&2
    exit 2
  fi
  autodl_turbo_on
  mkdir -p "$(dirname "$REPO_DIR")"
  echo "[oneclick] cloning $REPO_URL -> $REPO_DIR"
  git clone --depth 1 --branch "$REPO_BRANCH" "$REPO_URL" "$REPO_DIR"
  autodl_turbo_off
fi

if [[ "${AUTODL_UPDATE_REPO:-0}" == "1" && -d "$REPO_DIR/.git" ]]; then
  autodl_turbo_on
  echo "[oneclick] updating repo (ff-only): $REPO_DIR"
  if ! git -C "$REPO_DIR" pull --ff-only origin "$REPO_BRANCH"; then
    echo "[oneclick] WARN: repo update failed (local edits or diverged history); using existing checkout." >&2
  fi
  autodl_turbo_off
fi

PROJECT_DIR="$REPO_DIR/anima-style-lora"
if [[ ! -f "$PROJECT_DIR/scripts/cloud_bootstrap.sh" ]]; then
  echo "[oneclick] ERROR: project tree incomplete at $PROJECT_DIR" >&2
  exit 2
fi
cd "$PROJECT_DIR"

# shellcheck disable=SC1091
source "$PROJECT_DIR/scripts/autodl_env.sh"
autodl_assert_local_project "$PROJECT_DIR" || exit 3
autodl_print_storage_hint

# 1) Dataset: decrypt from file storage directly onto local disk (never extract back onto file storage).
DATASET_ARCHIVE="${AUTODL_DATASET_ARCHIVE:-$AUTODL_FS_DIR/tsukiyo_dataset_encrypted.7z}"
DATASET_DIR="$PROJECT_DIR/data/01_dataset"
dataset_ready() {
  [[ -d "$DATASET_DIR" ]] || return 1
  local imgs caps
  imgs="$(find "$DATASET_DIR" -maxdepth 1 -type f \( -name '*.png' -o -name '*.jpg' -o -name '*.jpeg' -o -name '*.webp' \) | wc -l | tr -d ' ')"
  caps="$(find "$DATASET_DIR" -maxdepth 1 -type f -name '*.txt' | wc -l | tr -d ' ')"
  [[ "$imgs" -ge 435 && "$caps" -ge 435 ]]
}

if dataset_ready; then
  echo "[oneclick] dataset present: $DATASET_DIR (skip decrypt)"
else
  if [[ ! -f "$DATASET_ARCHIVE" ]]; then
    echo "[oneclick] ERROR: dataset archive not found: $DATASET_ARCHIVE" >&2
    echo "[oneclick] expected $AUTODL_FS_DIR/tsukiyo_dataset_encrypted.7z (or set AUTODL_DATASET_ARCHIVE)." >&2
    exit 5
  fi
  if [[ "$DATASET_ARCHIVE" == "$AUTODL_FS_DIR"/* ]] && ! autodl_fs_mounted "$AUTODL_FS_DIR"; then
    echo "[oneclick] ERROR: $AUTODL_FS_DIR is not a mounted file-storage directory." >&2
    exit 5
  fi

  SEVEN_ZIP="$(command -v 7z || command -v 7zz || command -v 7za || true)"
  if [[ -z "$SEVEN_ZIP" ]]; then
    echo "[oneclick] 7z not found; installing p7zip-full ..."
    if command -v apt-get >/dev/null 2>&1; then
      apt-get update -qq
      DEBIAN_FRONTEND=noninteractive apt-get install -y -qq p7zip-full
    else
      echo "[oneclick] ERROR: 7z missing and apt-get unavailable; install p7zip-full manually." >&2
      exit 5
    fi
    SEVEN_ZIP="$(command -v 7z || command -v 7zz || command -v 7za || true)"
    if [[ -z "$SEVEN_ZIP" ]]; then
      echo "[oneclick] ERROR: 7z still unavailable after install." >&2
      exit 5
    fi
  fi

  DATASET_PW="${DATASET_7Z_PASSWORD:-}"
  if [[ -z "$DATASET_PW" && -n "${DATASET_7Z_PASSWORD_FILE:-}" ]]; then
    if [[ -f "$DATASET_7Z_PASSWORD_FILE" ]]; then
      DATASET_PW="$(tr -d '\r\n' < "$DATASET_7Z_PASSWORD_FILE")"
      echo "[oneclick] using dataset password from DATASET_7Z_PASSWORD_FILE"
    else
      echo "[oneclick] ERROR: password file not found: $DATASET_7Z_PASSWORD_FILE" >&2
      exit 5
    fi
  fi
  if [[ -z "$DATASET_PW" ]]; then
    if [[ -t 0 ]]; then
      read -rsp "[oneclick] dataset archive password (input hidden): " DATASET_PW
      echo
    else
      echo "[oneclick] ERROR: dataset password required; run interactively or set DATASET_7Z_PASSWORD / DATASET_7Z_PASSWORD_FILE." >&2
      exit 5
    fi
  fi
  if [[ -z "$DATASET_PW" ]]; then
    echo "[oneclick] ERROR: empty dataset password." >&2
    exit 5
  fi

  echo "[oneclick] decrypting $DATASET_ARCHIVE -> $PROJECT_DIR (local disk)"
  mkdir -p "$PROJECT_DIR/data"
  if ! "$SEVEN_ZIP" x -y -aoa -bd -bb0 -p"$DATASET_PW" -o"$PROJECT_DIR" "$DATASET_ARCHIVE" >/dev/null; then
    DATASET_PW=""
    echo "[oneclick] ERROR: dataset extraction failed (wrong password or corrupted archive)." >&2
    exit 5
  fi
  DATASET_PW=""
  unset DATASET_7Z_PASSWORD DATASET_7Z_PASSWORD_FILE 2>/dev/null || true
  if ! dataset_ready; then
    echo "[oneclick] ERROR: extracted dataset does not contain 435 images + 435 captions in $DATASET_DIR" >&2
    exit 5
  fi
  echo "[oneclick] dataset ready: $DATASET_DIR"
fi

# 2) Environment / sd-scripts / models / full preflight.
echo "[oneclick] running cloud_bootstrap.sh ..."
bash "$PROJECT_DIR/scripts/cloud_bootstrap.sh"

if [[ "${AUTODL_SKIP_TRAIN:-0}" == "1" ]]; then
  echo "[oneclick] AUTODL_SKIP_TRAIN=1: bootstrap done; not starting training."
  exit 0
fi

# 3) Training + per-epoch sample archive + HuggingFace LoRA upload + output sync (+ optional auto shutdown), one entry point.
# Default full run: rank sweep 32 -> 64 -> 128, each rank epoch 00 baseline + epochs 01-10, archived before continuing.
EPOCHS="${EPOCHS:-10}"
export EPOCHS
echo "[oneclick] starting training wrapper with RANKS=${RANKS:-32 64 128} EPOCHS=$EPOCHS hf_upload=${HF_UPLOAD_LORA:-1} ..."
exec bash "$PROJECT_DIR/scripts/autodl_run_epoch_comparison.sh"