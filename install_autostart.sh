#!/usr/bin/env bash
# 安装「开机自启」（三级自动适配）：
#   1) 有 systemd（PID1=systemd）→ 写 /etc/systemd/system/lora-pipeline.service 并 enable
#   2) 有 crontab → @reboot 一条
#   3) 都没有（AutoDL 容器常见）→ /etc/profile.d 钩子 + ~/.bashrc：首次打开终端/登录时后台拉起（每 boot 只拉一次）
# 跑完会打印怎么立刻启动、以及 AutoDL 的两种替代触发方式。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
chmod +x "$ROOT/run_boot.sh" "$ROOT/run_pipeline.sh" "$ROOT/install.sh" "$ROOT"/scripts/*.sh 2>/dev/null || true
SERVICE=/etc/systemd/system/lora-pipeline.service
HOOK=/etc/profile.d/zz-lora-pipeline.sh
METHODS=()

# ---- 1. systemd ----
if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1 && [ "$(ps -p 1 -o comm= 2>/dev/null | tr -d ' ')" = "systemd" ]; then
  if cat > "$SERVICE" <<EOF
[Unit]
Description=Illustrious XL LoRA auto pipeline
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$ROOT
ExecStart=/bin/bash $ROOT/run_boot.sh
Restart=no

[Install]
WantedBy=multi-user.target
EOF
  then
    systemctl daemon-reload && systemctl enable lora-pipeline.service && METHODS+=("systemd(/etc/systemd/system/lora-pipeline.service)")
  fi
fi

# ---- 2. crontab ----
if command -v crontab >/dev/null 2>&1; then
  TMP="$(mktemp)"
  ( crontab -l 2>/dev/null | grep -v "run_boot.sh" || true ) > "$TMP"
  echo "@reboot /bin/bash $ROOT/run_boot.sh" >> "$TMP"
  if crontab "$TMP" 2>/dev/null; then METHODS+=("crontab(@reboot)"); fi
  rm -f "$TMP"
fi

# ---- 3. profile.d / bashrc 钩子（非 systemd 时总是装上做兜底；AutoDL 主要靠它）----
if [ -z "${METHODS[0]:-}" ] || ! ps -p 1 -o comm= 2>/dev/null | grep -q systemd; then
  if [ -w /etc/profile.d ]; then
    cat > "$HOOK" <<EOF
# auto start illustrious-lora-pipeline once per boot (first login shell)
# 用 boot_id 标记避免每个新 SSH 会话都重复拉起 run_boot.sh
if [ -f "$ROOT/run_boot.sh" ]; then
  _lora_boot_id="\$(cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo unknown)"
  _lora_boot_mark="/tmp/zz-lora-pipeline.booted"
  if [ "\$(cat "\$_lora_boot_mark" 2>/dev/null || true)" != "\$_lora_boot_id" ]; then
    printf '%s\n' "\$_lora_boot_id" > "\$_lora_boot_mark" 2>/dev/null || true
    export LORA_PIPELINE_BOOTED=1
    ( nohup /bin/bash "$ROOT/run_boot.sh" >/dev/null 2>&1 & )
  fi
fi
EOF
    chmod 644 "$HOOK"
    touch "$HOME/.bashrc"
    grep -q "zz-lora-pipeline" "$HOME/.bashrc" 2>/dev/null || echo '[ -f /etc/profile.d/zz-lora-pipeline.sh ] && . /etc/profile.d/zz-lora-pipeline.sh' >> "$HOME/.bashrc"
    METHODS+=("profile.d+~/.bashrc($HOOK)")
  fi
fi

echo "================ 开机自启安装结果 ================"
if [ ${#METHODS[@]} -eq 0 ]; then
  echo "✗ 没找到可用的自启机制（无 systemd/crontab，/etc/profile.d 不可写）"
  echo "  手动启动：nohup bash $ROOT/run_boot.sh >/dev/null 2>&1 &"
  exit 1
fi
for m in "${METHODS[@]}"; do echo "  ✓ $m"; done
echo
echo "立刻开跑（不用等重启）：  nohup bash $ROOT/run_boot.sh >/dev/null 2>&1 &"
echo "看进度：  tail -f $ROOT/logs/boot.log  或  bash $ROOT/run_pipeline.sh status"
echo
echo "AutoDL 容器特别说明（普通实例没有 systemd，重启后不会自动执行开机脚本）："
echo "  方式 A：实例开机后，在 JupyterLab 终端里执行一次： nohup bash $ROOT/run_boot.sh >/dev/null 2>&1 &"
echo "  方式 B（真·开机自启）：把实例改成「弹性部署」，启动命令填： /bin/bash $ROOT/run_boot.sh"
echo "  方式 C：用「无卡模式」开机改好 config/pipeline.env，然后切 GPU 模式，开机后在终端触发一次方式 A"
echo "卸载：  bash $ROOT/uninstall_autostart.sh"