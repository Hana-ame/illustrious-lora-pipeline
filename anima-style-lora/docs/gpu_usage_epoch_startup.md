# GPU 利用率骤降（"usage 只有 30%"）排查记录 — 2026-12-28

记录对象：rank 32 第 4–6 个 epoch（`outputs/rank_sweep/rank_32/`），AutoDL vGPU-32GB（RTX 4080 SUPER 切片，`nvidia-smi` 32760 MiB）。

## 结论

- **训练阶段 GPU 利用率就是 100%**：16:30 / 17:12 用 `nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw` 实测 100%、~6.2 GB、250–254 W。不是限速/quota。
- **掉到 ~30% 的是 epoch 起步的缓存重建**：VAE 把 435 张图逐张编码成 latent（`dataset.py` → `caching latents...`，约 2 张/秒，3 分 45 秒），GPU 大部分时间在等读图/解码/写盘。AutoPanel 5 秒采样（`/root/autodl-tmp/.autodl/autopanel.monitor.db` 的 `usage_node.g[0].u`）在 16:25–16:30 的均值 = **28.6%**。
- **修复**：16:12:46 给 `scripts/train_anima_lora.sh` 加 `--cache_latents_to_disk` + `--cache_text_encoder_outputs_to_disk`（本次已同步进仓库）。epoch 4 是首次写盘（npz 出生时间 16:26–16:29），**epoch 5 起命中缓存，起步从 ~4m50s 降到 ~45 秒**。

## 分段 GPU 利用率（AutoPanel 5s 采样均值）

| 时段 | 阶段 | 均值 |
|---|---|---|
| 15:10–15:32 | epoch 2 训练 | 97.1% |
| 15:32–15:54 | epoch 2 权重扫描采样（48 张） | 78.2%（单次 0~100 跳） |
| 15:54–16:03 | 重启 + 加载 | 18.4% |
| 16:03–16:12 | epoch 3 训练 | 85.7% |
| 16:12–16:24 | epoch 3 权重扫描采样 | 70.7% |
| 16:25–16:30 | **epoch 4 起步（首次写 latent/TE 缓存）** | **28.6%** |
| 16:50–16:51 | epoch 5 起步（缓存命中） | 0%（13 个采样，~45s 空窗） |
| 16:51–16:53 | epoch 5 训练 | 84.4% |

## 证据（`/root/autodl-tmp/oneclick.log`）

epoch 4 起步（16:24:42 `[orchestrate] epoch 4/10` → 16:29:34 steps）：

- 16:24:55 `Loading dataset config` → 435 张图 + 435 caption 校验 OK
- 16:25:20 `caching latents with caching strategy.` / `caching latents...` → 0/435 → 435/435（~2 it/s）
- 16:29:05 `caching latents` 完成 → 16:29:06 `caching Text Encoder outputs`（18s）
- 16:29:24 `Loading Anima DiT model`（`anima-base-v1.0.safetensors`）→ 16:29:27 loaded
- 16:29:27–16:29:34 `Loading states from {'current_epoch': 3, ...}`（`tsukiyo_style_anima_v1_r32-state`）
- 16:29:34 `steps: 0/1740` 开始 epoch 4 训练 → 16:38:15 checkpoint ready

epoch 5 起步（16:50:25 → 16:51:13 steps，~45s）：

- `caching latents...` 435/435 **[00:00, 14690 it/s]**（命中 npz，没重写；npz mtime 仍是 16:28）
- `caching Text Encoder outputs` 435/435 秒过 → `no Text Encoder outputs to cache`
- 16:51:02 释放 VAE → 16:51:02–04 加载 DiT → 16:51:06 加载 optimizer state → 16:51:13 `steps 0/2175` → 16:59:55 checkpoint ready

epoch 6 起步（17:11:01 → 17:11:28 命中缓存，13515 it/s）→ 17:12:50 nvidia-smi 100%。

缓存文件：`data/01_dataset/*_anima.npz`（435 个 latent）+ `*_anima_te.npz`（435 个 TE 输出）共 870 个，birth 16:26–16:29。sd-scripts 每次仍会跑 `checking cache validity...`，按有效性决定是否重算（改 dataset.toml 的分辨率/bucket 或重打标后会自动重算）。

## 备注

- AutoDL 控制台实例列表页看到的 `CPU 6% / 内存 18% / 系统盘 20.29% / 数据盘 4.97%` 是按 16 核 / 62 GB 折算的 CPU/内存/磁盘，不是 GPU 利用率。
- 采样阶段（逐张生图）与加载阶段 GPU 利用率本来就会在 0~100 跳，看瞬时值会误以为掉性能；要看分段均值。