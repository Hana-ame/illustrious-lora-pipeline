#!/usr/bin/env bash
# ============================================================
# 总控流水线（对应《AI DRAW WORKFLOW BLUEPRINT · 角色 LoRA 炼成全流程指南》）
#   0 等素材 → 1 环境/依赖/模型资产 → 2 切镜/去重(头数+CCIP+哈希)/超分分流/打标(danbooru)/组数据集
#   → 3 v1 14epoch → v2 2epoch(d_coef=0.6) 续训 → 4 自动验收出图(Hires.fix + A/B) → 5 导出成品+模型卡
# 用法：
#   bash run_pipeline.sh            # 从头跑到完成（已完成的阶段自动跳过，可反复执行）
#   bash run_pipeline.sh status     # 看阶段状态
#   bash run_pipeline.sh reset      # 清掉阶段进度（素材/模型/输出文件保留）
#   FORCE=1 bash run_pipeline.sh    # 等价于 reset 后重跑
# ============================================================
set -uo pipefail
shopt -s nullglob
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
set -a; source "$ROOT/config/pipeline.env"; set +a
PY="${PYTHON:-python}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
STATE="$ROOT/data/.state"; LOG="$ROOT/logs/pipeline.log"
mkdir -p "$STATE" "$ROOT/logs" "$ROOT/data"
TRIGGER_SAFE="$(printf '%s' "$TRIGGER" | tr -c 'A-Za-z0-9_-' '_')"

log() { printf '[%s] [pipeline] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
is_done() { [ -f "$STATE/$1.done" ]; }
mark_done() { touch "$STATE/$1.done"; }

cmd="${1:-run}"
if [ "$cmd" = "status" ]; then
  echo "阶段状态（state=$STATE）:"
  for s in install assets split dedupe upscale tag build train_v1 train_v2 prompt_helper export; do
    if is_done "$s"; then echo "  ✓ $s"; else echo "  · $s (未完成)"; fi
  done
  [ -f "$ROOT/data/06_eval/report.html" ] && echo "  ✓ eval (report.html 已生成)" || echo "  · eval"
  exit 0
fi
if [ "$cmd" = "reset" ] || [ "${FORCE:-0}" = "1" ]; then
  rm -f "$STATE"/*.done "$ROOT/data/06_eval/report.html" 2>/dev/null || true
  log "已清空阶段进度（FORCE/reset）"
  [ "$cmd" = "reset" ] && exit 0
fi

# 同一时间只允许一个实例（开机自启 + 手动重跑不冲突）
exec 9>"$ROOT/logs/.pipeline.lock"
if ! flock -n 9; then
  echo "[pipeline] 已有另一个实例在跑（lock 被占），退出"
  exit 0
fi

# ---------- 通用 stage ----------
run_stage() {  # run_stage <name> <cmd...>
  local name="$1"; shift
  if is_done "$name"; then log "跳过 $name（已完成）"; return 0; fi
  log "== 开始 $name =="
  "$@" >>"$LOG" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then mark_done "$name"; log "✓ $name 完成"; else log "✗ $name 失败 rc=$rc（详见 $LOG）"; fi
  return $rc
}

any_img() {  # any_img <dir>
  local d="$1" f
  for f in "$d"/*.png "$d"/*.jpg "$d"/*.jpeg "$d"/*.webp "$d"/*.PNG "$d"/*.JPG "$d"/*.JPEG "$d"/*.WEBP; do
    [ -f "$f" ] && return 0
  done
  return 1
}
have_dataset() { [ -s "$ROOT/data/04_lora_dataset/dataset.toml" ] && { any_img "$ROOT/data/04_lora_dataset/color" || any_img "$ROOT/data/04_lora_dataset/bw"; }; }

log "================ 流水线启动 ================"
log "ROOT=$ROOT TRIGGER=$TRIGGER AUTO_MODE=$AUTO_MODE WAIT_FOR_DATA=$WAIT_FOR_DATA GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1 || echo 'no nvidia-smi')"

# ---------- STEP 0 等素材 ----------
HAVE_DATASET=0
while true; do
  if any_img "$ROOT/data/00_raw" || any_img "$ROOT/data/00_official_color" || any_img "$ROOT/data/00_ref"; then break; fi
  if have_dataset; then log "已有 data/04_lora_dataset/dataset.toml，直接进入训练阶段"; HAVE_DATASET=1; break; fi
  if [ "${WAIT_FOR_DATA:-1}" != "1" ]; then log "✗ 没找到素材（data/00_raw / data/00_official_color）且 WAIT_FOR_DATA=0 → 退出"; exit 1; fi
  log "等待素材：把漫画页/官方彩图放进 data/00_raw 和 data/00_official_color（每 30s 检查一次；也可放完再重跑本脚本）"
  sleep 30
done

# ---------- STEP 1 环境 + 资产 ----------
run_stage install bash "$ROOT/install.sh" || exit 1
if ! is_done check_env; then
  if $PY "$ROOT/scripts/check_env.py" >>"$LOG" 2>&1; then mark_done check_env; log "✓ check_env 通过"; else log "⚠ check_env 未通过（详见 $LOG 里的 [check] 行）——继续尝试，缺啥会报错"; fi
fi
if ! is_done assets; then
  log "== 开始 assets（下载底模/WD14/RealESRGAN，约 9GB，视网速 5–20 分钟）=="
  if $PY "$ROOT/scripts/fetch_assets.py" >>"$LOG" 2>&1; then mark_done assets; log "✓ assets 完成"; else log "✗ assets 失败（底模/WD14 没下全）→ 退出"; exit 1; fi
fi

# ---------- STEP 2 数据工程 ----------
if ! is_done dataset && [ "$HAVE_DATASET" = "1" ]; then
  log "跳过 STEP 2 数据工程（复用已有 data/04_lora_dataset/）"
  mark_done dataset
fi
if ! is_done dataset; then
  if ! is_done split; then rm -rf "$ROOT/data/01_panels"; mkdir -p "$ROOT/data/01_panels"; fi
  run_stage split "$PY" "$ROOT/scripts/split_panels.py" || exit 1
  if ! is_done dedupe; then rm -rf "$ROOT/data/02_candidates"; mkdir -p "$ROOT/data/02_candidates"; fi
  run_stage dedupe "$PY" "$ROOT/scripts/dedupe_ccip.py" || exit 1

  # 人工精挑 gate（流程图 Stage B 的「人工介入」）：AUTO_MODE=1 自动全收；AUTO_MODE=0 必须给 data/00_pick.txt
  if [ "${AUTO_MODE:-1}" != "1" ] && [ ! -s "$ROOT/data/00_pick.txt" ]; then
    log "⏸ AUTO_MODE=0：请打开 data/02_candidates/preview.html 勾选保留图，导出 manual_pick.txt 存为 data/00_pick.txt 后重跑本脚本"
    exit 0
  fi
  run_stage upscale "$PY" "$ROOT/scripts/upscale.py" || exit 1
  run_stage tag "$PY" "$ROOT/scripts/tag_wd14.py" || exit 1
  run_stage build "$PY" "$ROOT/scripts/build_dataset.py" || exit 1
  mark_done dataset
fi

# ---------- STEP 3 训练 ----------
if ! is_done train_v1; then
  log "== 开始 train_v1（约 1000–1800 步，3090/4090 约 1–2 小时）=="
  if bash "$ROOT/scripts/train.sh" v1 >>"$LOG" 2>&1; then mark_done train_v1; log "✓ train_v1 完成"; else log "✗ train_v1 失败 → 退出（修好后重跑本脚本会自动从这里续）"; exit 1; fi
fi
v1s=( "$ROOT/data/05_lora_models/${TRIGGER_SAFE}_v1"*.safetensors )
if [ "${CONTINUE_EPOCHS:-0}" -gt 0 ] && ! is_done train_v2; then
  if [ ${#v1s[@]} -eq 0 ]; then log "✗ 找不到 v1 输出（${TRIGGER_SAFE}_v1*.safetensors）；可把 pipeline.env 里 CONTINUE_EPOCHS 改 0 跳过 v2"; exit 1; fi
  V1_LAST="${v1s[${#v1s[@]}-1]}"
  log "== 开始 train_v2 续训（init=$V1_LAST，d_coef=$CONTINUE_D_COEF）=="
  if bash "$ROOT/scripts/train.sh" v2 "$V1_LAST" >>"$LOG" 2>&1; then mark_done train_v2; log "✓ train_v2 完成"; else log "✗ train_v2 失败 → 退出"; exit 1; fi
fi

# ---------- STEP 4 自动验收 ----------
if [ "${ENABLE_PROMPT_HELPER:-0}" = "1" ] && ! is_done prompt_helper; then
  run_stage prompt_helper "$PY" "$ROOT/scripts/prompt_helper.py" || log "⚠ prompt_helper 失败（不影响出图，用 config/prompts.txt）"
fi
if [ "${ENABLE_EVAL:-1}" = "1" ] && [ ! -f "$ROOT/data/06_eval/report.html" ]; then
  log "== 开始 eval（每个 ckpt 出图 + Hires.fix + A/B 对照）=="
  if $PY "$ROOT/scripts/generate_eval.py" >>"$LOG" 2>&1; then log "✓ eval 完成 → data/06_eval/report.html"; else log "⚠ eval 失败（不阻断成品：可稍后手动重跑 $PY scripts/generate_eval.py）"; fi
else
  log "跳过 eval（已有 report.html 或 ENABLE_EVAL=0）"
fi

# ---------- STEP 5 导出 ----------
run_stage export "$PY" "$ROOT/scripts/export_lora.py" || exit 1

log "🎉 全部完成！"
log "  成品 LoRA: $ROOT/data/05_lora_models/final/${TRIGGER_SAFE}_lora.safetensors"
log "  模型卡   : $ROOT/data/05_lora_models/final/README.md"
log "  验收对比 : $ROOT/data/06_eval/compare_grid.png 与 report.html（A/B + 各 epoch 横排）"
log "  全过程日志: $LOG"
exit 0