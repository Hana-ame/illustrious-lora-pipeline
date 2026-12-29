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
