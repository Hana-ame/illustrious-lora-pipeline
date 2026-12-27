#!/usr/bin/env bash
# 开机自启入口：等网络就绪几秒 → 跑总控 → 日志写 logs/boot.log
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/logs"
sleep 5
echo "===== boot $(date '+%F %T') =====" >> "$ROOT/logs/boot.log"
exec /bin/bash "$ROOT/run_pipeline.sh" >> "$ROOT/logs/boot.log" 2>&1