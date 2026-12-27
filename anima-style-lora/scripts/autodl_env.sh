#!/usr/bin/env bash
# Shared AutoDL layout / billing-safety helpers. Source this file; do not execute it.
#
# Official docs (2026-12-28 full help-doc read):
#   /root/autodl-fs  : network shared storage, durable, slow IO, 20GB free; keep bundles/archives/backups here.
#   /root/autodl-tmp : local data disk (50GB free, fast, NO redundancy); run training and write outputs here.
#   system disk /    : 30GB, local; do not put model caches or training data here.
#   HF_HOME/TMPDIR   : put on data disk so HuggingFace/temp files do not fill the 30GB system disk.
#
# Override for local tests (WSL/other non-AutoDL hosts) with AUTODL_ALLOW_NON_LOCAL=1.

AUTODL_FS_DIR="${AUTODL_FS_DIR:-/root/autodl-fs}"
AUTODL_LOCAL_ROOT="${AUTODL_LOCAL_ROOT:-/root/autodl-tmp}"
AUTODL_FS_SYNC_DIR="${AUTODL_FS_SYNC_DIR:-$AUTODL_FS_DIR/tsukiyo_outputs}"

if [[ -z "${AUTODL_CACHE_DIR:-}" && -d "$AUTODL_LOCAL_ROOT" ]]; then
  AUTODL_CACHE_DIR="$AUTODL_LOCAL_ROOT/cache"
fi
if [[ -n "${AUTODL_CACHE_DIR:-}" ]]; then
  export HF_HOME="${HF_HOME:-$AUTODL_CACHE_DIR/huggingface}"
  export TMPDIR="${TMPDIR:-$AUTODL_CACHE_DIR/tmp}"
  mkdir -p "$HF_HOME" "$TMPDIR" 2>/dev/null || true
fi

autodl_free_gb() {
  local path="$1"
  df -Pk -- "$path" 2>/dev/null | awk 'NR==2 { printf "%.1f", $4 / 1024 / 1024 }'
}

# True only when the file-storage directory exists AND (on real AutoDL) is an actual
# mount point. A failed network mount can leave an empty /root/autodl-fs directory on
# the 30GB system disk; -d alone would accept it and write backups there.
# AUTODL_ALLOW_NON_LOCAL=1 keeps directory-only behavior for local/WSL tests.
autodl_fs_mounted() {
  local dir="${1:-$AUTODL_FS_DIR}"
  [[ -d "$dir" ]] || return 1
  if [[ "${AUTODL_ALLOW_NON_LOCAL:-0}" == "1" ]]; then
    return 0
  fi
  if command -v mountpoint >/dev/null 2>&1; then
    mountpoint -q -- "$dir" || return 1
  fi
  return 0
}

autodl_assert_local_project() {
  local project_dir="$1"
  local real local_real fs_real
  real="$(cd "$project_dir" && pwd -P)"
  if [[ "${AUTODL_ALLOW_NON_LOCAL:-0}" == "1" ]]; then
    return 0
  fi

  if [[ -d "$AUTODL_FS_DIR" ]]; then
    fs_real="$(cd "$AUTODL_FS_DIR" && pwd -P)"
    if [[ "$real" == "$fs_real" || "$real" == "$fs_real"/* ]]; then
      echo "[autodl] ERROR: project is on network file storage ($real)." >&2
      echo "[autodl] Unpack/copy it to $AUTODL_LOCAL_ROOT/tsukiyo_run and run there." >&2
      echo "[autodl] File storage is durable but slow and has a 20GB free quota; do not run training on it." >&2
      return 3
    fi
  fi

  if [[ -d "$AUTODL_LOCAL_ROOT" ]]; then
    local_real="$(cd "$AUTODL_LOCAL_ROOT" && pwd -P)"
    if [[ "$real" != "$local_real" && "$real" != "$local_real"/* ]]; then
      echo "[autodl] ERROR: on AutoDL, run from the local data disk $AUTODL_LOCAL_ROOT (got $real)." >&2
      echo "[autodl] Copy the project to $AUTODL_LOCAL_ROOT/tsukiyo_run; system disk is only 30GB and network storage is slow." >&2
      echo "[autodl] Set AUTODL_ALLOW_NON_LOCAL=1 only to bypass this guard intentionally." >&2
      return 3
    fi
  fi
  return 0
}

autodl_check_free_gb() {
  local project_dir="$1" need="${2:-8}" have
  have="$(autodl_free_gb "$project_dir")"
  if [[ -z "$have" ]]; then
    echo "[autodl] WARN: cannot read free disk space for $project_dir" >&2
    return 0
  fi
  if awk -v h="$have" -v n="$need" 'BEGIN { exit !(h < n) }'; then
    echo "[autodl] ERROR: only ${have}GB free at $project_dir; need >= ${need}GB." >&2
    echo "[autodl] Free space on /root/autodl-tmp or lower AUTODL_MIN_FREE_GB only if you know the disk budget." >&2
    return 4
  fi
  echo "[autodl] disk free: ${have}GB at $project_dir (need >= ${need}GB)"
  return 0
}

autodl_print_storage_hint() {
  echo "[autodl] work dir: $PWD (must be on local disk $AUTODL_LOCAL_ROOT)"
  echo "[autodl] durable copy: $AUTODL_FS_DIR (network storage, 20GB free; uploads/backups only)"
  if [[ -n "${HF_HOME:-}" ]]; then
    echo "[autodl] cache dirs: HF_HOME=$HF_HOME TMPDIR=${TMPDIR:-unset}"
  fi
  echo "[autodl] billing: pay-as-you-go runs even when the GPU is idle; no-card mode is ¥0.1/h, not free."
  echo "[autodl] compliance: AutoDL terms prohibit illegal/pornographic/infringing content; train only authorized, compliant data."
}