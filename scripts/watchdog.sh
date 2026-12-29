#!/usr/bin/env bash
# ==============================================================================
# V3 watchdog: 监督并自动重试 V3 流水线阶段，保持 watchdog_status.txt 心跳，
# 失败时写 ALERT.txt；不覆写 train.env 的单源配置，不硬编码 HF 上传策略/5seed rank。
#
# 默认阶段：04(train) -> 05fast(快速验图) -> 05(全量常驻评测) -> 06(拼图) -> 07(5seed) -> 08(归档)。
# 只跑训练 + 快速验图：WATCHDOG_STAGES="04 05fast" bash scripts/watchdog.sh
# 可用阶段名：04 05fast 05 06 07 08
# 其他环境变量：
#   WATCHDOG_RANK=${WATCHDOG_RANK:-32}            # 32 或 64
#   WATCHDOG_STAGES="04 05fast"                  # 默认全链
#   WATCHDOG_ARCHIVE_ARGS="--skip-hf --shutdown" # 追加给 08_archive_to_remote.sh 的参数
# ==============================================================================
set -uo pipefail
export PATH=/root/miniconda3/bin:$PATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_common.sh"

RANK="${WATCHDOG_RANK:-32}"
if [[ "${RANK}" != "32" && "${RANK}" != "64" ]]; then
  echo "[watchdog] WATCHDOG_RANK 只支持 32 或 64，当前=${RANK}" >&2
  exit 2
fi

STAGES_STR="${WATCHDOG_STAGES:-04 05fast 05 06 07 08}"
ARCHIVE_ARGS_STR="${WATCHDOG_ARCHIVE_ARGS:-}"
# 5seed 默认 epoch=MAX_TRAIN_EPOCHS, weight=1.0；需要自定义可直接修改 WATCHDOG_STAGES 对应参数
FIVE_SEED_EPOCH="${WATCHDOG_5SEED_EPOCH:-${MAX_TRAIN_EPOCHS}}"
FIVE_SEED_WEIGHT="${WATCHDOG_5SEED_WEIGHT:-1.0}"

RUN_LOG="${WORK_ROOT}/watchdog_run.log"
STATUS="${WORK_ROOT}/watchdog_status.txt"
ALERT="${WORK_ROOT}/ALERT.txt"
LOCK="${WORK_ROOT}/.watchdog.pid"

if [[ -f "${LOCK}" ]] && kill -0 "$(cat "${LOCK}" 2>/dev/null)" 2>/dev/null; then
  echo "watchdog already running pid=$(cat "${LOCK}")"
  exit 0
fi
mkdir -p "${WORK_ROOT}"
echo $$ > "${LOCK}"

CURRENT_STAGE="init"
STAGE_ATTEMPT=0

write_status() {
  local ts gpu train_alive eval_alive last
  ts=$(date '+%F %T')
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1)
  train_alive=no; pgrep -f "anima_train_network.py" >/dev/null && train_alive=yes
  eval_alive=no; pgrep -f "resident_eval.py" >/dev/null && eval_alive=yes
  last=$(tail -c 1000 "${RUN_LOG}" 2>/dev/null | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-180)
  local npz lora samples sf s5
  npz=$(find "${DATA_SUPP_DIR}" -maxdepth 1 -type f -name '*.npz' 2>/dev/null | wc -l | tr -d ' ')
  if [[ "${EXPECTED_MAIN_COUNT:-0}" -gt 0 ]]; then
    npz=$((npz + $(find "${DATA_MAIN_DIR}" -maxdepth 1 -type f -name '*.npz' 2>/dev/null | wc -l | tr -d ' ')))
  fi
  lora=$(find "${OUTPUTS_ROOT}/rank_${RANK}/lora" -maxdepth 1 -type f -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ')
  samples=$(find "${OUTPUTS_ROOT}/rank_${RANK}/samples" -type f -name '*.png' 2>/dev/null | wc -l | tr -d ' ')
  sf=$(find "${OUTPUTS_ROOT}/rank_${RANK}/samples_fast" -type f -name '*.png' 2>/dev/null | wc -l | tr -d ' ')
  s5=$(find "${OUTPUTS_ROOT}/rank_${RANK}/eval_5seed" -type f -name '*.png' 2>/dev/null | wc -l | tr -d ' ')
  local tmp="${STATUS}.tmp.${BASHPID:-$$}"
  {
    echo "time: ${ts}"
    echo "stage: ${CURRENT_STAGE} (attempt ${STAGE_ATTEMPT})"
    echo "watchdog_pid: $$"
    echo "gpu_util%,mem_usedMiB,mem_totalMiB,tempC,powerW: ${gpu}"
    echo "train_proc: ${train_alive} | eval_proc: ${eval_alive}"
    echo "npz: ${npz} | lora_r${RANK}: ${lora} | samples_png: ${samples} | samples_fast_png: ${sf} | eval5seed_png: ${s5}"
    echo "last_log: ${last}"
  } > "${tmp}"
  mv -f "${tmp}" "${STATUS}"
}

write_alert() {
  local msg="$1"
  {
    echo "time: $(date '+%F %T')"
    echo "stage: ${CURRENT_STAGE} (attempt ${STAGE_ATTEMPT})"
    echo "message: ${msg}"
    echo "--- last log ---"
    tail -n 20 "${RUN_LOG}" 2>/dev/null
  } > "${ALERT}"
}

scripts_syntax_ok() {
  local f bad=""
  for f in "${SCRIPT_DIR}"/*.sh; do
    bash -n "${f}" 2>/dev/null || bad="${bad} $(basename "${f}")"
  done
  echo "${bad}"
  [[ -z "${bad}" ]]
}

run_stage() {
  local name="$1"; shift
  local rc bad
  while true; do
    STAGE_ATTEMPT=$((STAGE_ATTEMPT + 1))
    CURRENT_STAGE="${name}"
    if ! bad="$(scripts_syntax_ok)"; then
      write_alert "script syntax error:${bad}; waiting 60s for fix"
      echo "[watchdog $(date '+%F %T')] !!! syntax error in:${bad}, wait 60s" >> "${RUN_LOG}"
      sleep 60
      continue
    fi
    echo "[watchdog $(date '+%F %T')] >>> START ${name} (rank=${RANK}, attempt ${STAGE_ATTEMPT})" >> "${RUN_LOG}"
    write_status
    ( cd "${REPO_DIR}" && "$@" ) >> "${RUN_LOG}" 2>&1
    rc=$?
    echo "[watchdog $(date '+%F %T')] <<< END ${name} rc=${rc}" >> "${RUN_LOG}"
    write_status
    if [[ "${rc}" -eq 0 ]]; then
      rm -f "${ALERT}"
      return 0
    fi
    write_alert "stage ${name} failed rc=${rc}; retrying in 10s"
    echo "[watchdog $(date '+%F %T')] !!! ${name} failed rc=${rc}, retry in 10s" >> "${RUN_LOG}"
    sleep 10
  done
}

run_named_stage() {
  local s="$1"
  case "${s}" in
    04)
      run_stage "04_train_rank${RANK}" bash "scripts/04_train_rank${RANK}.sh"
      ;;
    05fast)
      if [[ -f "${SCRIPT_DIR}/05_eval_fast_rank32.sh" && "${RANK}" == "32" ]]; then
        run_stage "05_eval_fast_rank32" bash "scripts/05_eval_fast_rank32.sh"
      else
        echo "[watchdog $(date '+%F %T')] skip 05fast (no script for rank=${RANK})" >> "${RUN_LOG}"
      fi
      ;;
    05)
      run_stage "05_eval_resident_rank${RANK}" bash "scripts/05_eval_resident_rank${RANK}.sh"
      ;;
    06)
      run_stage "06_build_grids" bash "scripts/06_build_grids.sh" "${RANK}"
      ;;
    07)
      run_stage "07_eval_5seed_rank${RANK}" bash "scripts/07_eval_5seed_rank${RANK}.sh" "${FIVE_SEED_EPOCH}" "${FIVE_SEED_WEIGHT}"
      ;;
    08)
      # shellcheck disable=SC2206
      local extra=(${ARCHIVE_ARGS_STR})
      run_stage "08_archive_to_remote" bash "scripts/08_archive_to_remote.sh" "${RANK}" ${extra[@]+"${extra[@]}"}
      ;;
    *)
      echo "[watchdog] 未知阶段: ${s}" >&2
      exit 2
      ;;
  esac
}

# 心跳刷新
(
  while true; do
    write_status
    sleep 5
  done
) &
HB=$!
trap 'kill ${HB} 2>/dev/null || true; rm -f "${LOCK}"' EXIT INT TERM

for s in ${STAGES_STR}; do
  run_named_stage "${s}"
done

CURRENT_STAGE="DONE"
echo "[watchdog $(date '+%F %T')] === ALL DONE (stages: ${STAGES_STR}) ===" >> "${RUN_LOG}"
write_status
rm -f "${LOCK}"
trap - EXIT INT TERM
kill "${HB}" 2>/dev/null || true