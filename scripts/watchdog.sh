#!/usr/bin/env bash
# ==============================================================================
# V3 watchdog: 监督并自动重试 V3 流水线阶段，保持 watchdog_status.txt 心跳，
# 失败时写 ALERT.txt；不覆写 train.env 的单源配置，不硬编码 HF 上传策略/5seed rank。
#
# 默认阶段：04(train) -> 05(快验+全量+5-seed 合并单进程常驻评测) -> 06(拼图) -> 08(归档)。
# 只跑训练 + 合并评测：WATCHDOG_STAGES="04 05" bash scripts/watchdog.sh
# 可用阶段名：04 05 06 08（独立 05fast / 07 已合并进 05，显式指定会被跳过）
# 其他环境变量：
#   WATCHDOG_RANK=${WATCHDOG_RANK:-32}            # 32 或 64
#   WATCHDOG_STAGES="04 05"                      # 默认全链
#   WATCHDOG_ARCHIVE_ARGS="--skip-hf --shutdown" # 追加给 08_archive_to_remote.sh 的参数
#   WATCHDOG_MIN_TRAIN_SECONDS=${WATCHDOG_MIN_TRAIN_SECONDS:-1200} # 训练时长下限（1620 步约 25-30 分钟）
#   WATCHDOG_MIN_OPT_STEPS=${WATCHDOG_MIN_OPT_STEPS:-1500}         # 优化步数下限（V3 预期 1620）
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

STAGES_STR="${WATCHDOG_STAGES:-04 05 06 08}"
ARCHIVE_ARGS_STR="${WATCHDOG_ARCHIVE_ARGS:-}"
# 5seed 默认 epoch=MAX_TRAIN_EPOCHS(20=1620步), weight=1.0；需要自定义可直接修改 WATCHDOG_STAGES 对应参数
FIVE_SEED_EPOCH="${WATCHDOG_5SEED_EPOCH:-${MAX_TRAIN_EPOCHS}}"
FIVE_SEED_WEIGHT="${WATCHDOG_5SEED_WEIGHT:-1.0}"

RUN_LOG="${WORK_ROOT}/watchdog_run.log"
STATUS="${WORK_ROOT}/watchdog_status.txt"
ALERT="${WORK_ROOT}/ALERT.txt"
INVESTIGATION_LIST="${WORK_ROOT}/watchdog_investigation_list.txt"
LAST_STAGE_LOG="${WORK_ROOT}/.watchdog_last_stage.log"
LOCK="${WORK_ROOT}/.watchdog.pid"
MIN_TRAIN_SECONDS="${WATCHDOG_MIN_TRAIN_SECONDS:-1200}"
MIN_OPT_STEPS="${WATCHDOG_MIN_OPT_STEPS:-1500}"
LAST_STAGE_SECONDS=0
touch "${RUN_LOG}"

if [[ -f "${LOCK}" ]] && kill -0 "$(cat "${LOCK}" 2>/dev/null)" 2>/dev/null; then
  echo "watchdog already running pid=$(cat "${LOCK}")"
  exit 0
fi
mkdir -p "${WORK_ROOT}"
echo $$ > "${LOCK}"

CURRENT_STAGE="init"
STAGE_ATTEMPT=0
STAGE_FILE="${WORK_ROOT}/.watchdog_current_stage"
printf 'init (attempt 0)\n' > "${STAGE_FILE}"

write_status() {
  local ts gpu train_alive eval_alive last
  ts=$(date '+%F %T')
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1)
  train_alive=no; pgrep -f "anima_train_network.py" >/dev/null && train_alive=yes
  eval_alive=no; pgrep -f "resident_eval.py" >/dev/null && eval_alive=yes
  last=$(tail -c 1000 "${RUN_LOG}" 2>/dev/null | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-180)
  local stage_line
  stage_line=$(cat "${STAGE_FILE}" 2>/dev/null | tr -d '\r\n' || true)
  [[ -n "${stage_line}" ]] || stage_line="${CURRENT_STAGE} (attempt ${STAGE_ATTEMPT})"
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
    echo "stage: ${stage_line}"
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

abort_short_train() {
  local reason="$1"
  CURRENT_STAGE="ABORT:train_time_too_low"
  printf '%s (attempt %s)\n' "${CURRENT_STAGE}" "${STAGE_ATTEMPT}" > "${STAGE_FILE}"
  local msg="watchdog排查名单命中: ${reason}；终止后续步骤并立即关机"
  echo "[watchdog $(date '+%F %T')] !!! ${msg}" >> "${RUN_LOG}"
  write_alert "${msg}"
  {
    echo "time: $(date '+%F %T')"
    echo "stage: ${CURRENT_STAGE} (attempt ${STAGE_ATTEMPT})"
    echo "reason: ${reason}"
    echo "train_seconds: ${LAST_STAGE_SECONDS}"
    echo "min_train_seconds: ${MIN_TRAIN_SECONDS}"
    echo "min_opt_steps: ${MIN_OPT_STEPS}"
    echo "action: abort remaining stages; direct shutdown (no archive, no 30s delay)"
  } >> "${INVESTIGATION_LIST}"
  write_status
  kill "${HB:-}" 2>/dev/null || true
  rm -f "${LOCK}"
  sync
  echo "[watchdog $(date '+%F %T')] !!! 直接关机: shutdown -h now" >> "${RUN_LOG}"
  if [[ -x "/usr/bin/shutdown" ]]; then
    /usr/bin/shutdown -h now
  else
    shutdown -h now
  fi
  exit 0
}

check_train_anomalies() {
  local stage_log="${LAST_STAGE_LOG}"
  local resumed=0 steps="" reason=""
  if grep -q "跳过训练" "${stage_log}" 2>/dev/null; then
    echo "[watchdog $(date '+%F %T')] 04 跳过训练（最终 LoRA 已存在），不做训练时长异常判定" >> "${RUN_LOG}"
    return 0
  fi
  if grep -q "自动续训" "${stage_log}" 2>/dev/null; then
    resumed=1
    echo "[watchdog $(date '+%F %T')] 检测到断点续训，跳过训练时长下限判定，仅检查优化步数" >> "${RUN_LOG}"
  fi
  if [[ "${resumed}" -eq 0 && "${LAST_STAGE_SECONDS}" -lt "${MIN_TRAIN_SECONDS}" ]]; then
    reason="训练总时间过低: ${LAST_STAGE_SECONDS}s < ${MIN_TRAIN_SECONDS}s"
  fi
  steps=$(grep -aE 'total optimization steps' "${stage_log}" 2>/dev/null | tail -1 | sed -E 's/.*: *([0-9]+).*/\1/' || true)
  if [[ "${steps}" =~ ^[0-9]+$ && "${steps}" -lt "${MIN_OPT_STEPS}" ]]; then
    reason="${reason:+${reason}; }优化步数过低: ${steps} < ${MIN_OPT_STEPS}"
  fi
  if [[ -n "${reason}" ]]; then
    abort_short_train "${reason}"
  else
    echo "[watchdog $(date '+%F %T')] 训练时长/步数自检通过: ${LAST_STAGE_SECONDS}s, steps=${steps:-unknown}" >> "${RUN_LOG}"
  fi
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
  local rc bad start_bytes t0
  while true; do
    STAGE_ATTEMPT=$((STAGE_ATTEMPT + 1))
    CURRENT_STAGE="${name}"
    printf '%s (attempt %s)\n' "${CURRENT_STAGE}" "${STAGE_ATTEMPT}" > "${STAGE_FILE}"
    if ! bad="$(scripts_syntax_ok)"; then
      write_alert "script syntax error:${bad}; waiting 60s for fix"
      echo "[watchdog $(date '+%F %T')] !!! syntax error in:${bad}, wait 60s" >> "${RUN_LOG}"
      sleep 60
      continue
    fi
    echo "[watchdog $(date '+%F %T')] >>> START ${name} (rank=${RANK}, attempt ${STAGE_ATTEMPT})" >> "${RUN_LOG}"
    start_bytes=$(wc -c < "${RUN_LOG}" 2>/dev/null || echo 0)
    write_status
    t0=$(date +%s)
    ( cd "${REPO_DIR}" && "$@" ) >> "${RUN_LOG}" 2>&1
    rc=$?
    LAST_STAGE_SECONDS=$(( $(date +%s) - t0 ))
    tail -c +$((start_bytes + 1)) "${RUN_LOG}" > "${LAST_STAGE_LOG}" 2>/dev/null || true
    echo "[watchdog $(date '+%F %T')] <<< END ${name} rc=${rc} elapsed=${LAST_STAGE_SECONDS}s" >> "${RUN_LOG}"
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
      check_train_anomalies
      ;;
    05fast)
      echo "[watchdog $(date '+%F %T')] skip standalone 05fast: 已合并进 05_eval_resident_rank32.sh（同一常驻进程先快验再全量）" >> "${RUN_LOG}"
      ;;
    05)
      run_stage "05_eval_resident_rank${RANK}" bash "scripts/05_eval_resident_rank${RANK}.sh"
      ;;
    06)
      run_stage "06_build_grids" bash "scripts/06_build_grids.sh" "${RANK}"
      ;;
    07)
      echo "[watchdog $(date '+%F %T')] skip standalone 07_eval_5seed: 已合并进 05_eval_resident_rank32.sh（同一常驻进程先快验、全量后跑 5-seed，共用 DiT/VAE/TE 与 ep20 LoRA）" >> "${RUN_LOG}"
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
printf 'DONE (attempt %s)\n' "${STAGE_ATTEMPT}" > "${STAGE_FILE}"
echo "[watchdog $(date '+%F %T')] === ALL DONE (stages: ${STAGES_STR}) ===" >> "${RUN_LOG}"
write_status
rm -f "${LOCK}"
trap - EXIT INT TERM
kill "${HB}" 2>/dev/null || true