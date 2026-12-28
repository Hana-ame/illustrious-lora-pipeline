#!/usr/bin/env bash
# AutoDL-safe wrapper around scripts/run_epoch_comparison.sh.
#
# What it adds on top of the core orchestrator:
#   1. Refuses to run from /root/autodl-fs or the 30GB system disk when on AutoDL.
#   2. Sets HF_HOME / TMPDIR onto /root/autodl-tmp/cache and checks free space before renting GPU time.
#   3. Mirrors outputs to durable file storage after every epoch and at the end
#      (default: /root/autodl-fs/tsukiyo_outputs; override AUTODL_SYNC_DEST).
#      LoRAs are uploaded to HuggingFace by default and excluded from file storage (AUTODL_SYNC_LORAS=0);
#      set HF_UPLOAD_LORA=0 to disable HF upload and mirror LoRAs to file storage instead.
#   4. Optional auto power-off: AUTO_SHUTDOWN=1 after success, AUTO_SHUTDOWN_ON_ERROR=1 after failure.
#
# Usage (from /root/autodl-tmp/tsukiyo_run):
#   RANKS="32" EPOCHS=1 bash scripts/autodl_run_epoch_comparison.sh   # smoke one rank
#   RANKS="32 64 128" EPOCHS=10 AUTO_SHUTDOWN=1 bash scripts/autodl_run_epoch_comparison.sh  # default rank sweep
#   AUTODL_SYNC_AFTER_EPOCH=0 ...                                     # disable per-epoch mirror
#   AUTODL_MIN_FREE_GB=8 ...                                          # minimum free GB on local disk
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# shellcheck disable=SC1091
source "$SCRIPT_DIR/autodl_env.sh"
autodl_assert_local_project "$PROJECT_DIR" || exit 3
autodl_print_storage_hint
autodl_check_free_gb "$PROJECT_DIR" "${AUTODL_MIN_FREE_GB:-8}" || exit 4

export PYTHONUNBUFFERED=1
if [[ -z "${TMUX:-}" && -z "${STY:-}" && "${SKIP_DAEMON_WARN:-0}" != "1" ]]; then
  echo "[autodl] WARN: not inside screen/tmux. An SSH disconnect can kill training; use a JupyterLab terminal or run inside 'screen -S tsukiyo' / 'tmux new -s tsukiyo'." >&2
fi

SYNC_AFTER_EPOCH="${AUTODL_SYNC_AFTER_EPOCH:-1}"
SYNC_DEST="${AUTODL_SYNC_DEST:-$AUTODL_FS_SYNC_DIR}"
# Default: upload every LoRA checkpoint to HuggingFace promptly, and do NOT mirror LoRA
# files into the 20GB /root/autodl-fs; only samples go there (state stays local too).
HF_UPLOAD_LORA="${HF_UPLOAD_LORA:-1}"
export HF_UPLOAD_LORA
if [[ "$HF_UPLOAD_LORA" == "1" ]]; then
  AUTODL_SYNC_LORAS="${AUTODL_SYNC_LORAS:-0}"
else
  AUTODL_SYNC_LORAS="${AUTODL_SYNC_LORAS:-1}"
fi
export AUTODL_SYNC_LORAS
if [[ "$SYNC_AFTER_EPOCH" == "1" ]]; then
  if [[ "$SYNC_DEST" == "$AUTODL_FS_DIR" || "$SYNC_DEST" == "$AUTODL_FS_DIR"/* ]]; then
    if ! autodl_fs_mounted "$AUTODL_FS_DIR"; then
      echo "[autodl] ERROR: $AUTODL_FS_DIR is not a mounted directory (file storage unavailable); refusing to mirror there or write to system disk. Fix mount or set AUTODL_SYNC_AFTER_EPOCH=0 explicitly." >&2
      exit 5
    fi
  fi
  mkdir -p -- "$SYNC_DEST"
  export AUTODL_SYNC_AFTER_EPOCH=1
  export AUTODL_SYNC_DEST="$SYNC_DEST"
else
  export AUTODL_SYNC_AFTER_EPOCH=0
fi

if [[ "${AUTO_SHUTDOWN:-0}" == "1" || "${AUTO_SHUTDOWN_ON_ERROR:-0}" == "1" ]]; then
  if [[ ! -x /usr/bin/shutdown ]]; then
    echo "[autodl] ERROR: AUTO_SHUTDOWN requested but /usr/bin/shutdown is not executable; refusing to start." >&2
    exit 6
  fi
fi

on_exit() {
  local rc=$?
  # Cleanup/notification must never abort halfway: with set -e, a failed echo on a
  # closed SSH pipe would otherwise skip error-path sync and auto-shutdown.
  set +e
  trap - EXIT INT TERM HUP
  if [[ "$rc" -ne 0 ]]; then
    # rc=75 means another orchestrator owns the lock (this process did not start training):
    # never mirror or auto-shutdown a machine that may be training in the other process.
    if [[ "$rc" -eq 75 ]]; then
      echo "[autodl] rc=75: another run_epoch_comparison.sh owns the lock; skipping sync and auto-shutdown." >&2
      exit "$rc"
    fi
    echo "[autodl] ERROR: pipeline exited with rc=$rc. Local outputs remain at $PROJECT_DIR/outputs" >&2
    echo "[autodl] Check outputs/samples/pipeline.log; try to sync what exists before stopping." >&2
    if [[ "$SYNC_AFTER_EPOCH" == "1" && -d "$PROJECT_DIR/outputs" ]]; then
      AUTODL_SYNC_AFTER_EPOCH=1 bash "$SCRIPT_DIR/autodl_sync_outputs.sh" "$SYNC_DEST" || echo "[autodl] WARN: error-path output sync failed" >&2
    fi
    if [[ "${AUTO_SHUTDOWN_ON_ERROR:-0}" == "1" ]]; then
      echo "[autodl] AUTO_SHUTDOWN_ON_ERROR=1 -> /usr/bin/shutdown" >&2
      sync 2>/dev/null || true
      /usr/bin/shutdown || true
    fi
  else
    echo "[autodl] DONE. Outputs are in $PROJECT_DIR/outputs"
    if [[ "$SYNC_AFTER_EPOCH" == "1" ]]; then
      echo "[autodl] durable mirror: $SYNC_DEST"
    fi
    if [[ "${AUTO_SHUTDOWN:-0}" == "1" ]]; then
      echo "[autodl] AUTO_SHUTDOWN=1 -> /usr/bin/shutdown" >&2
      sync 2>/dev/null || true
      /usr/bin/shutdown || true
    fi
  fi
  exit "$rc"
}
trap on_exit EXIT
# Without explicit signal traps Bash's EXIT trap sees rc=0 on Ctrl-C/SIGTERM/SIGHUP,
# which takes the success branch and wrongly runs AUTO_SHUTDOWN=1. Map signals to
# proper non-zero codes so interrupt/disconnect is treated as a failure instead.
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

echo "[autodl] EPOCHS=${EPOCHS:-10} RANKS=${RANKS:-32 64 128} (use EPOCHS=1 RANKS=32 for first smoke test)"
echo "[autodl] sync_after_epoch=$SYNC_AFTER_EPOCH sync_dest=$SYNC_DEST sync_loras=$AUTODL_SYNC_LORAS hf_upload_lora=$HF_UPLOAD_LORA hf_repo=${HF_LORA_REPO:-Hana-ame/anima-tsukiyo-lora} auto_shutdown=${AUTO_SHUTDOWN:-0} auto_shutdown_on_error=${AUTO_SHUTDOWN_ON_ERROR:-0}"
bash "$SCRIPT_DIR/run_rank_sweep.sh"