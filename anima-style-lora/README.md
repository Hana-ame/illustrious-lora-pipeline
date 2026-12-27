# Anima 2B — Tsukiyo 画师风格 LoRA

训练底模：`Anima-Base v1.0`（Civitai 2458426 / HF `circlestone-labs/Anima`）
训练数据：[Artist] Tsukiyo 画集（e-hentai gid `3079737` / token `f615f34ce7`，435 页），逐张通过图片页的 **Download original** 入口下载原图。
触发词：`tsukiyo_style`

> 本地 GTX 750 Ti 2GB 不能训练（Anima 需要 bf16，实测峰值 ~11GB 级；16GB 卡是舒适线）。本目录已经把**数据、模型、打标、训练配置、云机脚本**准备好，上传到租来的 16GB GPU 机器即可开训。

## 已完成内容

| 项目 | 路径 | 说明 |
|---|---|---|
| 原始原图（435 张） | `data/00_raw_original/` | 图片页 `Download original`；无该链接的页面回退到页面主图 `#img`（`xres=org` 即原图）；下载清单/校验见 `data/.state/ehentai_originals_manifest.json` |
| 训练图集 | `data/01_dataset/` | 统一重命名 `tsukiyo_001.ext …`，保留原格式；逐张同名 `.txt` 字幕 |
| 字幕 | `data/01_dataset/tsukiyo_*.txt` | WD14 EVA02-Large v3 自动打标（general 标签，阈值 0.35，最多 40 个，去角色/分级标签），首词固定 `tsukiyo_style` |
| 数据集配置 | `data/training/dataset.toml` | resolution 1024×1024，bucket 512–1536 step 64，batch 1，`num_repeats=1`，`caption_dropout_rate=0.05`，`shuffle_caption=false` |
| 统计/报告 | `data/01_dataset/_dataset_stats.json`、`_tag_report.csv`、`_tag_freq.txt` | 分辨率、方向、重复、打标结果 |
| 官方 Anima 训练三件套 | `models/diffusion_models/anima-base-v1.0.safetensors`<br>`models/text_encoders/qwen_3_06b_base.safetensors`<br>`models/vae/qwen_image_vae.safetensors` | SHA256 已校验，与 HF `circlestone-labs/Anima` 一致 |
| WAI-ANIMA v1.0（出图/测试用） | `models/diffusion_models/WAI-ANIMA1.safetensors` | 与 Civitai 2544636 / version 2983680 的 `WAI-ANIMA1.safetensors` SHA256 一致 |
| WD14 打标模型 | `models/wd14/model.onnx`、`selected_tags.csv` | 仅重新打标时需要；训练不需要 |
| 训练入口 | `scripts/train_anima_lora.sh` + `configs/train.env` | 官方 `kohya-ss/sd-scripts` 的 `anima_train_network.py`（不是 SDXL 的脚本） |
| 云机一键初始化 | `scripts/cloud_bootstrap.sh`、`scripts/setup_sd_scripts.sh` | 检查 PyTorch≥2.5/CUDA → 装 sd-scripts 依赖 → 从 hf-mirror 下模型（校验 SHA256）→ 预检 |
| 预检 | `scripts/verify_assets.py` | 校验 435 张图、字幕、模型大小/SHA256、dataset.toml |

## 云端开训（推荐 Featurize A4000 16GB / AutoDL 4080 16GB）

镜像选带 **PyTorch ≥ 2.5 + CUDA 12**、支持 **bf16** 的实例；16GB 显存足够（A4000 16GB 约 ¥0.94/时）。

1. 上传项目：只需要 `scripts/`, `configs/`, `docs/`, `data/01_dataset/`, `data/training/`（`data/00_raw_original/` 是源备份，不必传；`models/` 可不传，云上自动下）。例如 Windows 上用 tar 排除大目录：
   ```powershell
   tar.exe -czf anima-style-lora-upload.tar.gz --exclude=data/00_raw_original --exclude=models --exclude=data/.state --exclude=outputs --exclude=vendor .
   ```
   （`data/01_dataset` 约 1.2GB，打包后仍约 1GB；如果平台上传慢，可只传图集和字幕。）
2. 进入项目目录，一键准备：
   ```bash
   bash scripts/cloud_bootstrap.sh
   ```
   它会：校验 GPU/PyTorch → `git clone` sd-scripts（直连失败自动走 `ghproxy.net` 镜像）→ `pip install -r requirements.txt` → 从 `hf-mirror.com` 并行下 3 个官方模型 + WAI-ANIMA 并校验 SHA256 → 跑 `verify_assets.py`。
3. 开始训练并产出评测图（10 epoch 全笛卡尔积）：
   ```bash
   EPOCHS=10 bash scripts/run_epoch_comparison.sh
   ```
   每完成一个 epoch 立刻生成该 epoch 的 48 张全组合图（见下文「Epoch 0–10 对比实验流程」）。如只训练不逐轮出图，可用 `SNAPSHOT_EPOCH_CKPT=1 bash scripts/train_anima_lora.sh`；其等价核心命令：
   ```bash
   accelerate launch --num_processes 1 --num_machines 1 --num_cpu_threads_per_process 1 \
     vendor/sd-scripts/anima_train_network.py \
     --pretrained_model_name_or_path models/diffusion_models/anima-base-v1.0.safetensors \
     --qwen3 models/text_encoders/qwen_3_06b_base.safetensors \
     --vae models/vae/qwen_image_vae.safetensors \
     --dataset_config data/training/dataset.toml \
     --output_dir outputs/tsukiyo_style_lora \
     --output_name tsukiyo_style_anima_v1 \
     --save_model_as safetensors \
     --network_module networks.lora_anima \
     --network_dim 16 --network_alpha 8 --network_train_unet_only \
     --learning_rate 1e-4 --optimizer_type AdamW8bit --lr_scheduler constant \
     --timestep_sampling sigmoid --discrete_flow_shift 1.0 \
     --max_train_epochs 10 --save_every_n_epochs 1 \
     --mixed_precision bf16 --gradient_checkpointing \
     --cache_latents --cache_text_encoder_outputs \
     --vae_chunk_size 64 --vae_disable_cache --qwen_image_vae_2d \
     --attn_mode torch --seed 42 \
     --max_data_loader_n_workers 2 --persistent_data_loader_workers
   ```
4. 产出：`outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-000001.safetensors` … `-000010.safetensors`（主入口逐 epoch 快照，epoch 1–10 都有编号文件）；无编号的 `tsukiyo_style_anima_v1.safetensors` 是最后 epoch 的副本；续训时用 `--resume` 指向 `*-state` 状态目录（详见下文）。

**时间/成本估算**：435 张 × 10 epoch = 4350 step；按官方 RTX PRO 6000 约 0.85 s/step，以及 A4000 16GB torch attention 约 1.5–2.5 s/step 估算，训练约 2–3 小时；另加 488 张评测图（按单张实测耗时估算：若 20 秒/张约 +2.7 小时）；按 ¥0.94/时训练本身约 ¥2–3（不含出图/开机/上传）。

## 可调参数（`configs/train.env`）

- `MAX_TRAIN_EPOCHS`（默认 10）：435 张 × 10 = 4350 步；主入口逐 epoch 训练并保留 1–10 每轮 checkpoint，可从中回退选最优 epoch，不必预先押注某一轮。
- `NETWORK_DIM` / `NETWORK_ALPHA`（默认 16 / 8）：官方示例是 dim 8；16 是画师风格常用默认，显存/文件更小可改 8。
- `GRADIENT_CHECKPOINTING_SKIP_BLOCKS`（默认 0）：16GB 卡可试 7（约 +3GB 显存，略快），OOM 就回 0。
- `BLOCKS_TO_SWAP`（默认 0）：实在 OOM 才设 >0（CPU↔GPU 换块，会变慢）。
- `QWEN_IMAGE_VAE_2D=1`：官方推荐的 2D VAE 路径，缓存更快、VAE 峰值显存约 1/3。
- `ATTN_MODE`（默认 torch）：不额外装 xformers/flash-attn；想更快可在装好 `flash-attn` 后改 `flash`。
- 重打标/改标注：`python scripts/tag_wd14.py`（本地已装 onnxruntime；改阈值 `--threshold`/`--max-tags`）；**改了 `data/training/dataset.toml` 的 caption_dropout_rate 需删除旧缓存重新训练**（脚本默认 `--cache_latents`/`--cache_text_encoder_outputs`，没有落盘缓存，主要影响下次启动）。

## 重要注意事项

- **必须 bf16**：fp16 在 Anima 上会 NaN；`--fp8_base` 对 Anima 不支持（会被脚本忽略/警告）。
- `--cache_text_encoder_outputs` 与 `shuffle_caption`、`caption_tag_dropout_rate`、`token_warmup_step` 互斥；本项目的 `dataset.toml` 已设 `shuffle_caption=false`、不使用 tag dropout。`caption_dropout_rate` 官方明确支持与缓存同用。
- 训练用 `anima_train_network.py` + `--network_module networks.lora_anima`，**不是** SDXL/Illustrious 的 `sdxl_train_network.py`。
- 出图验证：ComfyUI 用 Anima 工作流加载 `anima-base-v1.0.safetensors`（或 `WAI-ANIMA1.safetensors`）+ Qwen3 TE + Qwen-Image VAE，挂 `outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1.safetensors`，提示词以 `tsukiyo_style, 1girl, solo, ...` 开头；若用 WAI-ANIMA 出图，验证风格泛化更直观。
- 数据来源为 e-hentai 画师画集，仅用于个人本地/租卡训练，勿再分发原图或模型。
- `data/00_raw_original/` 原图保留不动；`data/01_dataset/` 是训练用规范化副本（去重/跳过损坏/过小图，详见 `_dataset_stats.json`）。
- 本机（Windows）仅完成数据/模型准备，未在本地跑训练；本地验证脚本：`python scripts/verify_assets.py --skip-hash`。

## Epoch 0–10 对比实验流程（全笛卡尔积）

固定评测提示词在 `configs/eval_prompts.txt`（4 个 prompt × 2 个 seed = 8 条 prompt/seed，832×1216，30 步，guidance 4.5，flow_shift 5.0），每次都用同一套 prompt/seed 生成，便于对比无 LoRA（epoch 00）与 epoch 1–10 的差异。

```bash
# 在云端项目根目录、已装好 sd-scripts 依赖后执行；输出 epoch 1–10 的
# tsukiyo_style_anima_v1-000001.safetensors ... -000010.safetensors
EPOCHS=10 bash scripts/run_epoch_comparison.sh
```

脚本会自动化：先生成 epoch 00（无 LoRA 基线，8 张）→ 第 1 个 epoch 训练完成后生成 epoch_01 的 48 张全组合图 → 用 `--save_state`/`--resume` 续训第 2…10 个 epoch，每完成一个 epoch 立刻生成该 epoch 的 48 张全组合图 → 输出拼图 `outputs/samples/epoch_00-10_compare.jpg`。

**10 epoch 全笛卡尔积方案**：`epoch(1–10) × weight(0.2/0.4/0.6/0.8/1.0/1.2) × prompt/seed(8 条)` = 每个 epoch `48` 张、10 个 epoch `480` 张；加上 `epoch_00_baseline` 的 8 张基线，**总计 488 张**。每个组合恰好一张图：

- `outputs/samples/epoch_00_baseline/`：无 LoRA 基线，8 张（8 条 prompt/seed）
- `outputs/samples/epoch_XX/weights/w_0.20/` … `w_1.20/`：每个权重目录 8 张（全 8 条 prompt/seed），每个 epoch 共 6×8=48 张
- `outputs/samples/epoch_XX/epoch_XX_weight_sweep.jpg`：该 epoch 权重对比拼图（7 行=base + 6 权重 × 8 列=8 个 prompt/seed）
- `outputs/samples/epoch_00-10_compare.jpg`：跨 epoch 对比拼图（11 行=base + epoch1–10 × 8 列，统一取权重 1.00）
- `outputs/samples/cartesian_report.json`：488 个格子的完整性检测报告
- `outputs/samples/pipeline.log`：带时间戳的启动/续跑/epoch 阶段日志，用于查看中断停在哪一步

### 中断复原（断点续跑）

SSH 断开、Ctrl-C 或机器重启后，**直接重新执行 `EPOCHS=10 bash scripts/run_epoch_comparison.sh` 即可**，不要删除 `outputs/tsukiyo_style_lora/*-state`、`*-state.prev` 或已经生成的编号 checkpoint。脚本会自动：

- 校验编号 checkpoint（safetensors 头/数据长度 + `ss_epoch` 匹配）→ 通过就跳过该 epoch 训练；
- 训练中断在 epoch 1 → 从头重跑；中断在 epoch e≥2 → 校验 `*-state/train_state.json` 的 `current_epoch == e-1` 后 `--resume` 继续；state 写入中断时回退到 `*-state.prev` 备份；
- 训练完成但编号快照缺失 → 用无编号 `<output_name>.safetensors`（校验 `ss_epoch == e`）原子补回；
- 样本目录中 8 个 seed 完整 → 跳过；不完整 → 清空该目录后重生成，避免重复 seed；
- 末尾重建拼图和 488 格笛卡尔积报告；`outputs/.run_epoch_comparison.lock` 防止两个主入口同时跑。

主轴完成后，可选超参探索（学习率、LoRA dim/alpha、调度器、caption dropout）见 `FROM_SCRATCH.md` 第 7.5 节。

单独运行权重扫描：

```bash
# 默认权重 0.2 0.4 0.6 0.8 1.0 1.2
bash scripts/generate_weight_sweep.sh outputs/samples/epoch_01/weights outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-000001.safetensors
# 自定义权重列表（也可在 configs/train.env 里改 WEIGHT_SWEEP）
bash scripts/generate_weight_sweep.sh outputs/samples/epoch_01/weights <ckpt> 0.3 0.5 0.7 1.0
# 单张/指定权重生成
bash scripts/generate_anima_samples.sh outputs/samples/test_w08 <ckpt> 0.8
# 重新拼权重对比图
python scripts/make_weight_grid.py outputs/samples
# 笛卡尔积完整性检测（epoch × 权重 × prompt/seed）
python scripts/check_sweep_cartesian.py outputs/samples
```

`check_sweep_cartesian.py` 会按 active 配置检查完整笛卡尔积：`epoch_00_baseline` 对应 `eval_prompts.txt` 全部 8 个 seed；每个 `epoch_XX/weights/w_XX` 都对应 `eval_prompts.txt` 全部 8 个 seed（6 个权重全查）；10 epoch 共 488 格。缺失、重复、多余图片/目录、无法解析 seed 的文件都会报 FAIL，并写 `outputs/samples/cartesian_report.json`；`run_epoch_comparison.sh` 末尾也会自动跑一次。

也可以单独运行：

```bash
bash scripts/generate_anima_samples.sh outputs/samples/epoch_00_baseline
# 单个 epoch 训练：
INITIAL_EPOCH=1 MAX_TRAIN_EPOCHS=1 SNAPSHOT_EPOCH_CKPT=1 SAVE_EVERY_N_EPOCHS=1 SAVE_STATE=1 bash scripts/train_anima_lora.sh
# 续训下一个 epoch（必须用 RESUME 状态目录，不能只加载 LoRA 权重）：
RESUME="$PWD/outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-state" INITIAL_EPOCH=2 MAX_TRAIN_EPOCHS=2 SNAPSHOT_EPOCH_CKPT=1 SAVE_EVERY_N_EPOCHS=1 SAVE_STATE=1 bash scripts/train_anima_lora.sh
bash scripts/generate_anima_samples.sh outputs/samples/epoch_01/weights/w_1.00 outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-000001.safetensors 1.0
```

逐 epoch 续训时，`RESUME` 指向的 `*-state` 目录恢复 model / optimizer / LR scheduler / Python、torch、CUDA、numpy RNG 状态；`INITIAL_EPOCH` 指定本次训练的 epoch 序号（1-based），`SNAPSHOT_EPOCH_CKPT=1` 会生成该 epoch 的 `*-00000e.safetensors`。只把上一轮 LoRA 权重作为 `--network_weights` 继续训练不等价，因为优化器动量、LR 调度器和随机状态会重置。

样本目录：10 epoch 全笛卡尔积共 488 张，约 0.8–1.2 GB，下载到本地后可直接删除云端 `outputs/samples/` 临时目录；模型检查点和训练 state 保留在云端，方便继续加 epoch。

## Pixiv 补充数据（LUKS 镜像）

Pixiv 用户 8968（月夜）公开作品原图作为补充数据，不混入现有 435 张 `data/00_raw_original/`，单独封装在：

- `upload_staging/tsukiyo_pixiv_supplement_luks.img`：128MB LUKS2 + ext4 镜像，含 27 张原图（72,890,198 bytes）+ 27 个 WD14 caption `.txt`（同 stem，格式 `tsukiyo_style, tag, ...`）+ `_tag_report.csv` / `_tag_freq.txt` + `manifest.json` + `README.txt`；密码与 `data/.state/encrypted_archive_password.txt` 相同；SHA256 `68c7a6825b1e558df7d92ba7d369ea9caf9fa4b41744fd901d086b504782e5b8`；已上传到 AutoDL 文件存储根目录（134,217,728 bytes）。
- `data/.state/pixiv_8968_manifest.json`：元数据/下载清单（标题、Pixiv 原始日文标签、原图 URL、镜像 URL、尺寸、SHA256、每页 caption 文件名与 WD14 标签）。
- Pixiv 补充图标注：`python scripts/tag_wd14.py --dir <挂载/导出目录> --prefix pixiv_ --trigger tsukiyo_style`（WD14 EVA02-Large v3 ONNX CPU，阈值 0.35，最多 40 个 general tag，丢弃 character/rating）；首次 26 张约 75s，2026-12-28 登录后新增 1 张约 3s；27 张 top tags 为 `1girlx25, blushx24, solox24, looking at viewerx24, long hairx22, very long hairx21`。原有 435 张数据集 caption 未改动。
- 下载脚本：`scripts/download_pixiv_originals.mjs`（通过本机 Edge CDP 9413 的现有 Pixiv tab 取链接，走 `https://pximg.moonchan.xyz` + 原路径镜像下载；无代理直连）。
- 封装脚本：`scripts/make_luks_vault.sh <src_dir> <vault_img> <size_mb> <password_file>`。

打开（WSL，需要 sudo）：`printf '%s' "$(cat data/.state/encrypted_archive_password.txt)" | sudo cryptsetup open --key-file - upload_staging/tsukiyo_pixiv_supplement_luks.img tsukiyo_pixiv && sudo mkdir -p /mnt/tsukiyo_pixiv && sudo mount /dev/mapper/tsukiyo_pixiv /mnt/tsukiyo_pixiv`；用完 `sudo umount /mnt/tsukiyo_pixiv && sudo cryptsetup close tsukiyo_pixiv`。

下次 LUKS 优化方案（本次镜像不重建，仅记录）：解锁时加 `--perf-no_read_workqueue --perf-no_write_workqueue`，挂载时加 `-o noatime`；例：`printf '%s' "$(cat data/.state/encrypted_archive_password.txt)" | sudo cryptsetup open --perf-no_read_workqueue --perf-no_write_workqueue --key-file - upload_staging/tsukiyo_pixiv_supplement_luks.img tsukiyo_pixiv && sudo mount -o noatime /dev/mapper/tsukiyo_pixiv /mnt/tsukiyo_pixiv`。用 `sudo cryptsetup status tsukiyo_pixiv` 看到 `flags: no_read_workqueue no_write_workqueue` 即生效；对 NVMe 上随机小文件 I/O 延迟有帮助。

注意：2026-12-28 Pixiv 已登录后重新枚举，`profile/all` 返回 27 个公开作品（原 26 个 + 新可见作品 `88439348`「☘」，xRestrict=0），已全部下载并打标；如后续仍有登录/R18 隐藏作品差异，可重跑 `node scripts/download_pixiv_originals.mjs` 补齐（会跳过已有文件）。

## 参考

- sd-scripts Anima 训练官方文档：`docs/anima_train_network.md`（原链接 `https://github.com/kohya-ss/sd-scripts/blob/main/docs/anima_train_network.md`）
- Anima 模型：`https://huggingface.co/circlestone-labs/Anima`
- WAI-ANIMA：`https://civitai.com/models/2544636`（version 2983680；HF 镜像 `LarryAIDraw/WAI-ANIMA1`，SHA256 与 Civitai API 一致）
- 画集：`https://e-hentai.org/g/3079737/f615f34ce7/`