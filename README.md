# tsukiyo_v3 Clean Pipeline (`v3-clean-pipeline`)

基于 V2 工程底座（零软链、本地隔离、两阶段全显存常驻、低秩热切 LoRA）重构的 **V3 27 图纯 LUKS 收敛版**，彻底解决 V2 欠拟合与对照组混杂问题。

## V3 核心改动（对比 V2）
1. **独立隔离目录 `/root/autodl-tmp/tsukiyo_v3/`**：与 V2 旧配置、旧权重彻底分离，杜绝静默串读旧 `train.env`（`01` 步自动优先从 `/root/autodl-tmp/tsukiyo_v2/models/` 本地真拷贝底模提速，零软链）。
2. **27 图收敛超参**：`dataset.toml` 仅保留 `02_pixiv_supplement` 且 `num_repeats = 12`（`324` 样本/epoch，消除所有单图桶），`Global BS = 2×2 = 4`、`10 epoch ≈ 810 优化步`、`LR = 6e-5`、`rank32 / alpha32 (scale=1.0)`。
3. **4 分钟科学快验（`05_eval_fast_rank32.sh`）**：用 4 条精选词（2 条白底粉彩同域 + 2 条暗夜/室内跨域）跑**同 prompt `w=0.0` 净底模对照** + `ep 2/4/6/8/10 @ w=1.0`，直接出总览拼图，先验收画风再决定是否跑全量 372 张。
4. **归档后可选自动关机**：`08_archive_to_remote.sh 32 --shutdown` 在远端校验 100% 通过后倒计时 30 秒执行 `/usr/bin/shutdown`。

## 标准运行顺序

```bash
cd /root/autodl-tmp/tsukiyo_v3/anima-style-lora

bash scripts/01_stage_to_tmp.sh          # 1. 拷底模 + 锁 sd-scripts + 只读解 LUKS 27 图（跳过 7z）
bash scripts/02_preflight_check.sh       # 2. 零软链 + SHA256 + 27 图字幕 + batch_size 强校验
bash scripts/03_build_cache.sh           # 3. 一次性建 54 个 .npz 磁盘缓存
bash scripts/04_train_rank32.sh          # 4. 单进程常驻训满 10 epoch（~810 步，~12-15 分钟）
bash scripts/05_eval_fast_rank32.sh      # 5. 快速科学验图（24 张 + 总览拼图，~4 分钟）

# 确认画风达标后，可选跑全量评测 + 归档 + 自动关机：
bash scripts/05_eval_resident_rank32.sh   && bash scripts/06_build_grids.sh 32   && bash scripts/08_archive_to_remote.sh 32 --shutdown
```

## Watchdog 自动链路

```bash
# 默认全链：04 -> 05fast -> 05 -> 06 -> 07 -> 08，失败自动重试，每 5s 刷新状态与 GPU 指标
bash scripts/watchdog.sh

# 只跑训练 + 快速验图（按 V3 快速验收流程先看画风）
WATCHDOG_STAGES="04 05fast" bash scripts/watchdog.sh

# 可选：归档后自动关机 / 跳过 HF 上传 / 指定 rank
WATCHDOG_ARCHIVE_ARGS="--skip-hf --shutdown" bash scripts/watchdog.sh
WATCHDOG_RANK=32 WATCHDOG_STAGES="04 05fast" bash scripts/watchdog.sh

# 状态与日志
cat /root/autodl-tmp/tsukiyo_v3/watchdog_status.txt
tail -f /root/autodl-tmp/tsukiyo_v3/watchdog_run.log
```

- 不覆写 `configs/train.env` 任何配置；rank、阶段、归档参数仅通过上面的显式环境变量控制。
- 启动/重试前先对 `scripts/*.sh` 做 `bash -n` 语法预检；失败写 `watchdog_run.log` 和 `ALERT.txt`，阶段成功会清除 `ALERT.txt`。
- 所有阶段脚本各自获取全局 GPU flock；watchdog 本身不占卡。
