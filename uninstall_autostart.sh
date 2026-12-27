#!/usr/bin/env bash
# 卸载 install_autostart.sh 装的三路自启（systemd / crontab / profile.d）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE=/etc/systemd/system/lora-pipeline.service
HOOK=/etc/profile.d/zz-lora-pipeline.sh

if [ -f "$SERVICE" ]; then
  systemctl disable lora-pipeline.service 2>/dev/null || true
  rm -f "$SERVICE"
  systemctl daemon-reload 2>/dev/null || true
  echo "✓ 已移除 systemd service"
fi
if command -v crontab >/dev/null 2>&1; then
  TMP="$(mktemp)"
  ( crontab -l 2>/dev/null | grep -v "run_boot.sh" || true ) > "$TMP"
  if crontab "$TMP" 2>/dev/null; then echo "✓ 已移除 crontab @reboot"; fi
  rm -f "$TMP"
fi
if [ -f "$HOOK" ]; then rm -f "$HOOK"; echo "✓ 已移除 $HOOK"; fi
if [ -f "$HOME/.bashrc" ]; then
  sed -i '/zz-lora-pipeline/d' "$HOME/.bashrc" 2>/dev/null || true
  echo "✓ 已清理 ~/.bashrc 引用"
fi
echo "卸载完成（正在跑的流水线进程不会被杀：pkill -f run_boot.sh 可停）"