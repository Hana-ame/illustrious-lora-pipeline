# INDEX

- [0. 筹备阶段](#s0)
- [1. 定案阶段](#s1)
- [2. 准备数据阶段](#s2)
  - [2.1 原图获取](#s2-1)
  - [2.2 清洗与规范化](#s2-2)
  - [2.3 自动打标（caption）](#s2-3)
  - [2.4 数据集配置与预检](#s2-4)
  - [2.5 可选：Pixiv 补充数据](#s2-5)
- [3. 模型与环境准备](#s3)
- [4. 云端上传与开机](#s4)
- [5. 训练阶段](#s5)
- [6. 出图与权重扫描阶段（10 epoch 全笛卡尔积）](#s6)
- [7. 验收与选型](#s7)
  - [7.5 可选：超参探索阶段（主轴完成后）](#s7-5)
- [8. 收尾与交付](#s8)
- [9. 常见坑（速查）](#s9)

---

# FROM SCRATCH — Anima 2B Tsukiyo 画风 LoRA TODO

> 目标：从零做出一个可用的 Anima 2B 画师风格 LoRA，并完成逐 epoch / 逐权重对比与验收。
> 触发词：`tsukiyo_style`。本地只做准备，不用本机训练。

<a id="s0"></a>

## 0. 筹备阶段

- [ ] 确认目标与边界：Anima 2B 画师风格 LoRA；数据/模型仅自用，不再分发原图；R18 发布只走 `civitai.red`。**合规前提**：只使用有权使用且平台条款允许的数据；AutoDL 服务协议禁止淫秽色情/侵权内容，违规可封号且预缴费用可能作为违约金；LUKS 加密不等于平台合规。
- [ ] 准备仓库：`E:\knowledge-base\projects\illustrious-lora-pipeline\anima-style-lora`（或 clone 本仓库后进入 `anima-style-lora/` 目录）。
- [ ] 准备账号与额度：AutoDL 账号（支持文件存储）；文件存储总占用 < 20GB 免费额度，只放模型/加密数据包/输出备份（不放代码包，代码直接 GitHub clone）；本地数据盘 `/root/autodl-tmp` 默认 50GB 免费。
- [ ] 选卡（AutoDL 官方文档 2026-12-28）：优先 **RTX 3090 24GB ×1**（官方“性价比首选”，按量参考约 ¥1.7/h，以控制台实时价/会员价为准）；备选 4090 24GB（更强但更贵）；A4000 16GB 为底线且可能 OOM。镜像要求 **PyTorch 2.5.1 + Python 3.12 + CUDA 12.4**（bf16 必需；30 系需 CUDA 11.1+）。
- [ ] 准备 SSH / JupyterLab 终端：训练用 `screen`/`tmux` 或 JupyterLab 终端守护，日志重定向到文件；关浏览器不影响 JupyterLab 任务，但 SSH 断线会杀普通进程。
- [ ] 确认磁盘：工作目录必须在本地盘 **`/root/autodl-tmp/tsukiyo_run`**（不要在 30GB 系统盘或 `/root/autodl-fs` 上跑训练/解压数据集）；模型约 5.6GB（核心三件套）+ 数据集约 1.2GB + 3 rank 输出（LoRA 约 7.1GB/样本约 0.8–1.2GB/本地 state 约 3–4GB）约 17–19GB，50GB 本地盘足够；文件存储只同步样本（约 2.4–3.6GB；LoRA 上传 HuggingFace、不写文件存储；state 也不同步），加现有模型/数据约 7GB 总占用约 9.4–10.6GB <20GB。
- [ ] 记录本次实验目录与日期：每个 rank 独立 `outputs/rank_sweep/rank_<n>/{lora,samples}/`；完整 AutoDL 步骤见 `docs/autodl_deployment.md`。

<a id="s1"></a>

## 1. 定案阶段

- [ ] 底模定案：Anima Base v1.0（`models/diffusion_models/anima-base-v1.0.safetensors`，2B DiT、3.89GB）。
- [ ] 配套模型定案：Qwen3 0.6B 文本编码器（`models/text_encoders/qwen_3_06b_base.safetensors`）+ Qwen-Image VAE（`models/vae/qwen_image_vae.safetensors`）；WAI-ANIMA1 仅作出图对照。
- [ ] 训练超参定案（`configs/train.env`）：rank sweep `NETWORK_DIM=NETWORK_ALPHA=32/64/128`（`RANKS="32 64 128"`）、`LEARNING_RATE=2e-5`、`AdamW8bit`、`constant`、`MIXED_PRECISION=bf16`、`SAVE_PRECISION=bf16`、`seed=42`、`max_epochs=10`、`batch=1`、`save_every_n_epochs=1`、`save_state=1`、`HF_UPLOAD_LORA=1`、`HF_LORA_REPO=Hana-ame/anima-tsukiyo-lora`（private）、`HF_LORA_PRIVATE=1`。
  - 依据 Anima 官方模型卡：rank 32 LoRA 从 LR `2e-5` 起步、轻量训练、不训练 LLM adapter；画风/复杂细节采用 `alpha=rank`（缩放 1.0）。`RANKS=32` 主跑、64/128 作为后续候选逐步验证（rank128 也逐 epoch 全保留）。bf16 LoRA 单文件约 92/184/368 MB（32/64/128）；`alpha` 数值不改文件大小。
  - 每个 LoRA checkpoint（每 epoch 编号文件 + 最终无编号文件）生成即上传 HuggingFace 的 `rank_<n>/<filename>`；token 由运行环境提供（`HF_TOKEN` / `HF_TOKEN_FILE` / HF token 存储），不写进仓库/日志；上传失败 exit 13 保留本地副本可重试；`/root/autodl-fs` 不写 LoRA。
- [ ] 数据参数定案：1024×1024、bucket 512–1536 step 64、`num_repeats=1`、`shuffle_caption=false`；`caption_dropout_rate` 已移除（与 `--cache_text_encoder_outputs` 冲突，`verify_assets.py` 会拦截 >0 的配置）。
- [ ] 触发词定案：`tsukiyo_style`。
- [ ] 评测提示词表定案：`configs/eval_prompts.txt` 全部 8 条（4 prompt × 2 seed）作为唯一全笛卡尔积提示词表；`configs/eval_weight_prompts.txt` 仅作 legacy 兼容别名（内容同步为 8 条）；若采用 `docs/eval_prompt_table_draft.md` 的 8 prompt 方案，先写入 `eval_prompts.txt` 再继续。
- [ ] 权重扫描范围定案：默认 `0.2 0.4 0.6 0.8 1.0 1.2`（`WEIGHT_SWEEP`），参考权重 `1.0`。
- [ ] 预算定案：默认 3 rank × 10 epoch = 13050 step 训练 + 每 rank 488 张评测图（合计 1464 张），费用约单 rank 的 3 倍；默认 `RANKS="32 64 128"`、`EPOCHS=10` 逐轮生成 0–10 样本图归档（每轮 LoRA 生成即上传 HF），如需先压测可显式 `RANKS=32 EPOCHS=1` 冒烟，按实测 `s/it` 与单张出图耗时重新估算总时长/费用并记录可接受最高费用（显存 OOM 时 `BLOCKS_TO_SWAP=4` 会变慢）。按量计费从开机算到关机、空转也计费；无卡模式 ¥0.1/h 不是免费。想先省钱可 `RANKS=32` 只跑 32，再决定是否 `RANKS="64 128"` 续跑。

<a id="s2"></a>

## 2. 准备数据阶段

<a id="s2-1"></a>

### 2.1 原图获取

- [ ] 下载 e-hentai 画集原图（gid `3079737` / token `f615f34ce7`，435 页，入口用页面 Download original）：
  ```bash
  node scripts/download_ehentai_originals.mjs
  ```
- [ ] 核对 `data/00_raw_original/` 文件数与清单：`data/.state/ehentai_originals_manifest.json`（435 张、无失败项；失败可重跑补漏）。

<a id="s2-2"></a>

### 2.2 清洗与规范化

- [ ] 生成训练图集（统一重命名 `tsukiyo_001...`、保留原格式、去重/跳过损坏/过小图）：
  ```bash
  python scripts/prepare_dataset.py
  ```
- [ ] 核对产出：`data/01_dataset/`、`data/training/dataset.toml`、`data/01_dataset/_dataset_stats.json`。
- [ ] 抽查 10–20 张：方向、分辨率、无重复、无错图。

<a id="s2-3"></a>

### 2.3 自动打标（caption）

- [ ] 准备 WD14 模型：`models/wd14/model.onnx` + `selected_tags.csv`（没有时跑 `node scripts/download_wd14.mjs`）。
- [ ] 生成字幕（WD14 EVA02-Large v3 ONNX，CPU，阈值 0.35，最多 40 个 general tag，丢弃 character/rating）：
  ```bash
  python scripts/tag_wd14.py
  ```
- [ ] 核对：每张图有同名 `.txt`；首词为 `tsukiyo_style`；`_tag_report.csv` / `_tag_freq.txt` 已生成。
- [ ] 人工抽查 10 条字幕：无明显错标/漏标/敏感分级标签。

<a id="s2-4"></a>

### 2.4 数据集配置与预检

- [ ] 检查 `data/training/dataset.toml`：`image_dir` 指向 `data/01_dataset`，1024×1024（整数）、bucket、batch 1、`shuffle_caption=false`、无 `caption_dropout_rate`（与缓存 TE 输出冲突）。
- [ ] 本地快速预检（不校验大模型 hash）：
  ```bash
  python scripts/verify_assets.py --skip-hash
  ```

<a id="s2-5"></a>

### 2.5 可选：Pixiv 补充数据（LUKS 镜像，仅本地/自控环境）

> **AutoDL 合规红线**：AutoDL 服务协议 4.2.7 禁止散布淫秽、色情内容，4.3.1 禁止侵害知识产权，6.1/6.2 要求数据合法且有授权，5.3 规定违规可封号/终止服务、预缴费用可作违约金并清空数据。LUKS 只防静态泄露，不等于平台合规；**AutoDL 适配流程不把此 LUKS 镜像解开或并入训练集**，只在本地/自控 GPU 环境使用；已上传的 `tsukiyo_pixiv_supplement_luks.img` 请自行评估删除。

- [ ] 登录现有 Edge Pixiv tab（要下隐藏/R18 作品时）；公开作品直接跑：
  ```bash
  node scripts/download_pixiv_originals.mjs
  ```
- [ ] 打标（前缀 `pixiv_`）：
  ```bash
  python scripts/tag_wd14.py --dir data/pixiv_8968_originals --prefix pixiv_ --trigger tsukiyo_style
  ```
- [ ] 封装加密镜像并删除明文：
  ```bash
  bash scripts/make_luks_vault.sh data/pixiv_8968_originals upload_staging/tsukiyo_pixiv_supplement_luks.img 128 data/.state/encrypted_archive_password.txt
  ```
- [ ] **下次在云服务器 / NVMe 上打开 LUKS 镜像（性能优化方案）**：解锁加 `--perf-no_read_workqueue --perf-no_write_workqueue`，挂载加 `-o noatime`：
  ```bash
  printf '%s' "$(cat data/.state/encrypted_archive_password.txt)" | sudo cryptsetup open \
    --perf-no_read_workqueue --perf-no_write_workqueue \
    --key-file - upload_staging/tsukiyo_pixiv_supplement_luks.img tsukiyo_pixiv
  sudo mkdir -p /mnt/tsukiyo_pixiv
  sudo mount -o noatime /dev/mapper/tsukiyo_pixiv /mnt/tsukiyo_pixiv
  sudo cryptsetup status tsukiyo_pixiv   # 应看到 flags: no_read_workqueue no_write_workqueue
  ```
  - 预期损耗：AES-NI 硬件加速下，大文件顺序读写约 **5%~10%**；大量小文件随机读写约 **15%~30%**（镜像套在宿主机文件系统 + Loop I/O 调度）；稀疏镜像首次写入略慢，写过之后恢复正常。
  - 用完关闭：`sudo umount /mnt/tsukiyo_pixiv && sudo cryptsetup close tsukiyo_pixiv`。
- [ ] 若要在本地/自控环境把补充图并入训练：导出/解包到 `data/01_dataset/`（含同名 `.txt`），重新跑 `verify_assets.py` 和 `prepare_dataset.py`，确认数量与配置后再训练；**不要在 AutoDL 上做这一步**（合规风险，见上方红线）。

<a id="s3"></a>

## 3. 模型与环境准备

- [ ] 本地准备三件套 + WAI（跳过已有文件）：
  ```bash
  python scripts/download_models.py
  ```
- [ ] 本地/云端全量校验模型 SHA256：
  ```bash
  python scripts/verify_assets.py
  ```
- [ ] 云端开机后（仓库/工作目录在 `/root/autodl-tmp/tsukiyo_run`，不是系统盘/文件存储）准备环境；推荐直接用单脚本（会自动调用 `cloud_bootstrap.sh`、解密数据集并按 `EPOCHS` 开训）：
  ```bash
  source /etc/network_turbo
  git clone --depth 1 https://github.com/Hana-ame/illustrious-lora-pipeline.git /root/autodl-tmp/tsukiyo_run
  bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
  ```
  按 AutoDL 官方《学术资源加速》文档，GitHub 操作前先 `source /etc/network_turbo`（`autodl_oneclick.sh` 在 clone/update 前、`setup_sd_scripts.sh` 在拉取 sd-scripts 前也会自动加载，并在 GitHub 操作后 unset 代理）。也可在 `cd /root/autodl-tmp/tsukiyo_run/anima-style-lora` 后单独跑 `bash scripts/cloud_bootstrap.sh`：
  - 脚本先检查本地盘位置与剩余空间（默认要求 ≥12GB）、PyTorch≥2.5/CUDA、`verify_assets.py --dataset-only`；任一项失败在准备模型前退出。
  - 默认把 `HF_HOME`/`TMPDIR` 指到 `/root/autodl-tmp/cache`，装固定 `SD_SCRIPTS_COMMIT=88ff6b5391e89822d0463df8769591273d0d28b1` 的 sd-scripts；**优先从 `/root/autodl-fs` 复制核心三模型到本地盘并校验大小+SHA256，文件存储没有/损坏才从 `hf-mirror.com` 下载**（约 5.6GB；WAI-ANIMA1 需 `INCLUDE_WAI=1`），末尾全量 `verify_assets.py` 不通过即停。
  - 确认项：PyTorch≥2.5 + CUDA 12 可用、`vendor/sd-scripts/anima_train_network.py` 存在、`nvidia-smi` 显存≥16GB（推荐 24GB）、bf16 可用。

<a id="s4"></a>

## 4. 云端上传与开机（AutoDL 适配）

- [ ] 确认 AutoDL 文件存储（`/root/autodl-fs`）已有：`anima-base-v1.0.safetensors`、`qwen_3_06b_base.safetensors`、`qwen_image_vae.safetensors`、`tsukiyo_dataset_encrypted.7z`、`SHA256SUMS.txt`；**不放任何代码包/临时包**（旧 `anima_*.tar.gz` 已删除），**文件存储总占用必须 <20GB**，不要用 probe 文件试上传协议；不要把明文数据集/LUKS 密码上传。
- [ ] 开卡：AutoDL 按量计费 → **vGPU-32GB / 3090 24GB ×1** → 镜像 **PyTorch 2.5.1 + Python 3.12 + CUDA 12.4**；数据盘保持默认 50GB 免费容量（不付费扩容）；不要共用实例跑其他任务。
- [ ] 在实例内（JupyterLab 终端或 `screen`/`tmux`）先按 AutoDL 官方文档 `source /etc/network_turbo`，再 clone 代码到本地盘，然后只跑一个脚本（自动解密数据集、bootstrap、默认 `RANKS="32 64 128"` 且每 rank `EPOCHS=10`，逐轮生成样本/拼图后同步留档；`RANKS=32 EPOCHS=1` 可冒烟，`RANKS=32` 只跑 32）：
  ```bash
  source /etc/network_turbo
  git clone --depth 1 https://github.com/Hana-ame/illustrious-lora-pipeline.git /root/autodl-tmp/tsukiyo_run
  bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
  ```
  - 脚本会从 `/root/autodl-fs/tsukiyo_dataset_encrypted.7z` 解密解压到 `/root/autodl-tmp/tsukiyo_run/anima-style-lora/`（`data/01_dataset/` 435 图 + 435 caption；明文只留本地盘）；密码交互式隐藏输入，也支持 `DATASET_7Z_PASSWORD_FILE` / `DATASET_7Z_PASSWORD`；缺 `7z` 会自动安装 p7zip-full。
  - 随后调用 `cloud_bootstrap.sh`（见第 3 节），全量预检 OK 后自动进入 `autodl_run_epoch_comparison.sh`。
- [ ] 另开终端跑 `nvidia-smi` 与 `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`，确认 GPU 可见。

<a id="s5"></a>

## 5. 训练阶段

- [ ] 复核 `configs/train.env`：`NETWORK_DIM=NETWORK_ALPHA=32`（rank sweep 由 `RANKS` 逐个覆盖为 32/64/128）、`LEARNING_RATE=2e-5`、`SAVE_PRECISION=bf16`、`MAX_TRAIN_EPOCHS=10`、`SAVE_STATE=1`、`MIXED_PRECISION=bf16`、`BLOCKS_TO_SWAP=0`；16GB 卡保持 `GRADIENT_CHECKPOINTING_SKIP_BLOCKS=0`。
  - epoch 预算参考（435 张、batch 1，1 epoch=435 step）：每个 rank 跑 10 epoch（4350 step），每轮保留 checkpoint，可在 1–10 中回退选最优；画风 LoRA 常见 3–8 epoch，若 10 epoch 过拟合就选更早 epoch 或降低权重。Anima 官方示例为 `max_train_epochs=10`。
- [ ] （可选）先跑 `RANKS=32 EPOCHS=1` 冒烟（默认是 3 rank × 10 epoch；只有显式设置才只跑 1 epoch）；必须用 AutoDL 入口（拒绝非本地盘、自动同步 outputs 回文件存储）：
  ```bash
  # 在 screen/tmux 或 JupyterLab 终端里
  RANKS=32 EPOCHS=1 bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
  ```
  记录实际 `s/it`、单张出图耗时和显存峰值；另开终端 `tail -f outputs/rank_sweep/rank_32/samples/pipeline.log`。
- [ ] 完整跑 32→64→128 并逐轮画图留档（默认 `RANKS="32 64 128"`、`EPOCHS=10`；已完成 rank/epoch 自动跳过并从 state 续跑；`AUTO_SHUTDOWN=1` 全部 rank 成功后自动 `/usr/bin/shutdown`，失败自动关机需另加 `AUTO_SHUTDOWN_ON_ERROR=1`）。开跑前先在终端提供 HF token（不落盘/不进仓库）：
  ```bash
  read -rsp 'HF token: ' HF_TOKEN; echo; export HF_TOKEN
  # 或 export HF_TOKEN_FILE=/root/autodl-tmp/hf_token   # chmod 600，只在本地盘
  RANKS="32 64 128" EPOCHS=10 AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
  ```
  脚本会：解密数据（若未解）→ bootstrap/预检 → 预检 HF token/仓库（`upload_lora_to_hf.sh --check`）→ 对每个 rank：epoch 00 基线 8 张并同步样本 → 每轮训练 epoch e 完成后立即上传编号 LoRA 到 HF → 生成该轮 48 张全组合图 → 立即重建该轮 `epoch_XX_weight_sweep.jpg` 并把**样本**同步到 `/root/autodl-fs/tsukiyo_outputs/` 留档（LoRA 不写入文件存储），再进下一轮 → 最后 epoch 上传无编号最终模型、重建跨 epoch 拼图和 488 格完整性报告 → 进入下一个 rank。想先只跑 32：`RANKS=32`；之后续跑：`RANKS="64 128"`。
  - 每个 rank 每个 epoch 结束都会产出编号文件：`outputs/rank_sweep/rank_<n>/lora/tsukiyo_style_anima_v1_r<n>-000001.safetensors` 到 `...-000010.safetensors`（`SNAPSHOT_EPOCH_CKPT=1` 把每轮最终的无编号 `<output_name>.safetensors` 复制成编号文件；之前 epoch 的编号文件不会被删除；bf16 单文件约 92/184/368 MB 对应 rank 32/64/128）；无编号最终模型 `<output_name>.safetensors` 也单独上传 HF。HF remote 路径为 `rank_<n>/<filename>`；已上传且远端 size 相同则幂等跳过；上传失败 exit 13，本地副本保留，重跑续传。
  - 每 epoch 评测图为 `outputs/rank_sweep/rank_<n>/samples/epoch_XX/weights/w_0.20 → w_1.20/`，每个权重目录 8 张（`configs/eval_prompts.txt` 的 4 prompt × 2 seed），共 48 张/epoch；基线 `epoch_00_baseline/` 8 张，每个 rank 总计 `8 + 10×48 = 488` 张（3 rank 共 1464 张）。
  - 默认 `HF_UPLOAD_LORA=1`、`AUTODL_SYNC_LORAS=0`：同步只镜像样本/report（`*.safetensors` 和 `*-state*` 都留本地盘，不写入 20GB 文件存储）；同步前按整个 `/root/autodl-fs` 默认 19GB 硬预算拦截，超过直接 exit 12 拒绝复制，绝不碰 20GB 上限；`AUTODL_SYNC_STATES=1` 才同步 state，`HF_UPLOAD_LORA=0` 回退为把 LoRA 同步文件存储（需自己承担 20GB）；`AUTODL_FS_BUDGET_GB` 可改预算。同步失败会报错并停止（本地盘无冗余，不能静默继续）；如需指定其它备份位置用 `AUTODL_SYNC_DEST=/root/autodl-fs/你的目录`，不建议关闭 `AUTODL_SYNC_AFTER_EPOCH`。
- [ ] 中断复原（SSH 断开 / Ctrl-C / 机器重启后）：直接重新执行同一条 wrapper/oneclick 命令，不要删 `outputs/rank_sweep/rank_<n>/lora/*-state`、`*-state.prev` 与已有 checkpoint；脚本按 rank 依次恢复状态并续跑（已完成的 rank/epoch 自动跳过）。
  - 编号 checkpoint 存在且 safetensors 头/连续 data_offsets/数据长度与 `ss_epoch` 均校验通过 → 跳过该 epoch 训练；
  - 训练中断的当前 epoch：`epoch 1` 从头重跑（同时清掉旧 `*-state.prev`）；`epoch >=2` 校验 state 目录的 `train_state.json` 的 `current_epoch == e-1` 且 `model.safetensors`/`optimizer.bin`/`scheduler.bin`/`random_states_0.pkl` 齐全未截断后 `--resume` 续训；若 state 写入中断/损坏，从 `*-state.prev` 原子恢复并重试当前 epoch；备份 state 时也先复制到临时目录校验通过再原子替换，不会覆盖已经有效的备份；
  - 训练完成且 state 已推进到 epoch e，但编号快照缺失：从无编号 `<output_name>.safetensors`（校验 `ss_epoch == e`）原子补回；若只有无编号 checkpoint 而 state 未到 e（保存中途中断的边界），则从 `*-state.prev` 恢复并重训该 epoch，不会误跳过；
  - 基线/权重样本目录：8 个 seed 齐全且每张图都能完整解码、尺寸 832×1216 才跳过；缺图/截断/尺寸不符/重复目录先清空再重生成，避免重复 seed 文件；
  - 每个 epoch 的 48 张样本与 `epoch_XX_weight_sweep.jpg` 生成后立即同步，不等到最后；末尾再重建全量拼图 `epoch_00-10_compare.jpg` 与 488 格 `cartesian_report.json`（拼图失败直接报错退出）；
  - 并发运行由 `outputs/.run_epoch_comparison.lock` 阻止（子进程不继承锁 fd）；锁冲突使用专用退出码 75，wrapper 不会把它误当训练失败去同步/自动关机；现场日志写入各 rank 的 `outputs/rank_sweep/rank_<n>/samples/pipeline.log`（带时间戳，显示逐 epoch 停在哪一步）；逐 epoch 续训仅支持 `LR_SCHEDULER=constant`，其它调度器会直接拒绝运行。
- [ ] 如需手动单 epoch / 续训：
  ```bash
  INITIAL_EPOCH=1 MAX_TRAIN_EPOCHS=1 SNAPSHOT_EPOCH_CKPT=1 SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 bash scripts/train_anima_lora.sh
  RESUME="$PWD/outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-state" INITIAL_EPOCH=2 MAX_TRAIN_EPOCHS=2 SNAPSHOT_EPOCH_CKPT=1 SAVE_STATE=1 SAVE_EVERY_N_EPOCHS=1 bash scripts/train_anima_lora.sh
  ```
  - 续训必须走 `RESUME=<output_name>-state` 状态目录（含 model/optimizer/scheduler 和 Python/torch/CUDA/numpy RNG 状态），不能只加载 LoRA `.safetensors`；只挂 LoRA 会重置 optimizer/LR 调度器/step，不等价于连续训练。
  - `INITIAL_EPOCH` 用于指定本次从第几个 epoch 开始（sd-scripts 的 `train_state.json` 在分开启动时会重置 global_step，不能靠 `MAX_TRAIN_EPOCHS` 累加来自动跳 epoch）；`SNAPSHOT_EPOCH_CKPT=1` 会在训练结束后把 `<output_name>.safetensors` 复制成 `<output_name>-00000e.safetensors`（sd-scripts 不写最后一个 epoch 的编号 checkpoint）。
- [ ] 训练中观察：日志里的 `s/it`、loss 是否 NaN、每次 epoch 是否有 checkpoint `*-000001.safetensors` 等；OOM 时设 `BLOCKS_TO_SWAP=4` 重试（变慢）。
- [ ] 记录实际训练耗时与费用（按平台账单/小时价）。

<a id="s6"></a>

## 6. 出图与权重扫描阶段（每个 rank 的 10 epoch 全笛卡尔积）

**方案定义**：每个 rank 独立做同一套固定 3 因子完整笛卡尔积（每个组合恰好 1 张图；默认 rank 32/64/128 各一份）：
- `epoch`：01–10（另有 `epoch_00_baseline` 无 LoRA 基线，不参与权重因子，共 8 张）
- `weight`：`0.2 0.4 0.6 0.8 1.0 1.2`（6 档）
- `prompt/seed`：`configs/eval_prompts.txt` 全部 8 条（4 prompt × 2 seed：1101/1102/1201/1202/1301/1302/1401/1402）

每 epoch：`6 × 8 = 48` 张；10 epoch：`480` 张；加基线：**总 488 张**。所有图固定 832×1216、30 步、guidance 4.5、flow_shift 5.0、负向提示词一致，跨 epoch/权重只变 LoRA 文件与 multiplier。

- [ ] 确认评测提示词固定（同 prompt、同 seed、同分辨率、同采样参数；跨 epoch/权重不变）。
- [ ] 单权重出图（`<n>` 为 32/64/128；rank 路径）：
  ```bash
  bash scripts/generate_anima_samples.sh outputs/rank_sweep/rank_32/samples/test_w08 <checkpoint.safetensors> 0.8
  ```
- [ ] 单 checkpoint 全笛卡尔积出图（6 权重 × 8 prompt/seed = 48 张，写入 `outputs/rank_sweep/rank_<n>/samples/epoch_XX/weights/w_XX/`）：
  ```bash
  bash scripts/generate_weight_sweep.sh outputs/rank_sweep/rank_32/samples/epoch_01/weights <checkpoint.safetensors>
  ```
- [ ] 单 epoch 补全/重跑：只需删除该 epoch 下缺失或不完整的 `weights/w_XX/` 目录后重跑上面的权重扫描；默认 `WEIGHT_SWEEP_SKIP_EXISTING=1` 会跳过有效目录、只重做缺失/损坏目录，只有想整批强制重生成时才设 `WEIGHT_SWEEP_SKIP_EXISTING=0`。
- [ ] 拼图（成果图；每个 rank 分别执行）：
  ```bash
  python scripts/make_weight_grid.py outputs/rank_sweep/rank_32/samples
  python scripts/make_epoch_grid.py outputs/rank_sweep/rank_32/samples
  ```
  产出：每个 rank 每个 epoch 一张 `epoch_XX/epoch_XX_weight_sweep.jpg`（行=base + 6 权重，列=8 个 prompt/seed）；跨 epoch 一张 `samples/epoch_00-10_compare.jpg`（行=epoch 00 基线 + epoch 01–10，列=8 个 prompt/seed，取权重 1.00）。
- [ ] 笛卡尔积检测（必须 PASS，否则重跑缺失组合；每个 rank 分别检查）：
  ```bash
  python scripts/check_sweep_cartesian.py outputs/rank_sweep/rank_32/samples --epochs 10
  ```
  报告：该 rank 的 `samples/cartesian_report.json`；期望 `epochs=1..10 × weights(6) × prompts(8) + baseline(8) = 488 cells`，缺失、重复、多出的 seed/目录均会报 FAIL。

<a id="s7"></a>

## 7. 验收与选型

- [ ] 对比无 LoRA 基线 vs epoch 1–10：画风相似度、脸部/线稿、提示词遵循度、背景细节。
- [ ] 对比各权重：低权重是否没味道、1.0 是否自然、1.2 是否过曝/糊/崩坏；重点看手、眼睛、脸、身体比例。
- [ ] 选出最像目标画师且不崩的 epoch + 权重（记录：epoch=__、weight=__）。
- [ ] 固定权重再验证其他 prompt（换头发颜色/服装/场景）；必要时用 WAI-ANIMA1 做泛化对照。
- [ ] 如仍欠拟合：保留现有 state，续训到 6–10 epoch；如过拟合：选更早 epoch 或更低权重。

<a id="s7-5"></a>

### 7.5 可选：超参探索阶段（主轴完成后）

> 默认主轴已经包含 `RANKS="32 64 128"`、alpha=rank、LR 2e-5、bf16 保存；只有在 3 rank 主轴完成后仍想继续调参才做。固定最优 rank/epoch、seed 和评测提示词/采样参数；一次只改一组超参，记录配置与费用。

- [ ] 先定固定预算：从主轴结果确定目标 rank、目标 epoch（默认 10；或主轴选出的最优 epoch），所有候选跑到同一预算后再对比。
- [ ] 第 1 组（优先）：学习率（保持胜出 rank 的 `NETWORK_DIM=NETWORK_ALPHA`、AdamW8bit、constant）：`1e-5`、`2e-5`（基线）、`5e-5`；先只跑这 3 个。Anima 官方提示 rank 32 从 2e-5 起步，不要直接回到 1e-4。
- [ ] 第 2 组：alpha 缩放（固定胜出 rank 与最佳 LR）：保持当前 `alpha=dim`（缩放 1.0）对比 `alpha=dim/2`（缩放 0.5，等价于更弱更新）；记录效果和收敛速度。
- [ ] 第 3 组（可选）：优化器 / LR 调度：`AdamW8bit + constant`（基线）对比 `AdamW8bit + cosine`。`cosine` 依赖总步数，必须按固定目标 epoch 一次连续跑到结束，不要用逐 epoch 改 `MAX_TRAIN_EPOCHS` 的方式 resume。
- [ ] 第 4 组（可选）：`caption_dropout_rate`（`0.0` / `0.05` / `0.1`）；当前默认配置已禁用它（与 `--cache_text_encoder_outputs` 冲突）；若要做需先改训练脚本关闭 TE 输出缓存并重新生成缓存，不建议首轮尝试，且一次只改这一项。
- [ ] 每个候选使用独立 `OUTPUT_DIR` / `OUTPUT_NAME`（如 `outputs/hyperparam/rank32_lr3e-5`）与独立 `SAMPLES_ROOT`，不要覆盖主轴 checkpoint 和状态；用同一套评测提示词、seed、权重（默认 1.0）出对比图，盲看选型。
- [ ] 成本控制：按顺序先跑学习率 3 个；只有明显收益再做 alpha/调度组。每个候选记录耗时、费用、LoRA 文件大小、loss 和显存；结果确认后才把胜出参数写回 `configs/train.env`。

<a id="s8"></a>

## 8. 收尾与交付

- [ ] 下载/备份选定 checkpoint 与样本图；样本每 rank 488 张、约 0.8–1.2GB，3 rank 约 2.4–3.6GB；LoRA 约 7.1GB 已上传 HF `Hana-ame/anima-tsukiyo-lora`（私有）并在本地 50GB 盘留一份（如需释放本地盘可手动删除已上传副本）；记录文件名与 SHA256；确认样本已同步到 `/root/autodl-fs/tsukiyo_outputs/`，且文件存储不含 `*.safetensors` LoRA 与 state。
- [ ] 数据合规：原图/补充图加密保存；不要在公开仓库提交 `data/`、`models/`、`uploads/`；AutoDL 文件存储保持 < 20GB；AutoDL 上只使用有权使用且平台条款合规的数据，Pixiv 补充 LUKS 不进入 AutoDL 流程。
- [ ] 关闭云端 GPU：在控制台点“关机”（保留数据 15 天、停止 GPU 计费），不要点“释放”；确认实例已关机。若用 `AUTO_SHUTDOWN=1` 跑 wrapper，确认输出已同步后再自动关机；保留需要的 checkpoint/state。
- [ ] 更新项目文档：本次选择、权重、seed、prompt 表版本、检测报告、耗时/费用。
- [ ] 可选发布 Civitai（R18 走 `civitai.red`）：登录 → 创建模型（Type=LoRA、Category=Style、Base Model=Anima、trigger `tsukiyo_style`）→ 上传 `.safetensors` → 写版本/训练参数 → 发示例图（mature 标记）→ 复核 CircleStone 非商用许可后再发布。

<a id="s9"></a>

## 9. 常见坑（速查）

- [ ] 必须 `bf16`；fp16 会 NaN；不要开 `--fp8_base`。
- [ ] 用 `anima_train_network.py` + `networks.lora_anima`，不是 SDXL 训练脚本。
- [ ] `caption_dropout_rate` 已从 `dataset.toml` 移除（与 `--cache_text_encoder_outputs` 冲突，`verify_assets.py` 预检拦截 >0）；`cache_text_encoder_outputs` 与 `shuffle_caption` 等互斥，保持 `shuffle_caption=false`。
- [ ] AutoDL：不要在 `/root/autodl-fs`（网络盘、20GB 免费）或 30GB 系统盘解压/训练；仓库/工作目录放 `/root/autodl-tmp/tsukiyo_run`，`autodl_oneclick.sh` / `cloud_bootstrap.sh` / `autodl_run_epoch_comparison.sh` 会强制检查。`HF_HOME`/`TMPDIR` 指到 `/root/autodl-tmp/cache`。
- [ ] AutoDL：按量计费从开机到关机（空转也计费）；无卡模式 ¥0.1/h 不是免费；普通容器连续关机 15 天释放并清空数据；训练完“关机”不“释放”；用 `autodl_oneclick.sh` / `autodl_run_epoch_comparison.sh` 每 epoch 同步输出，全量成功后可用 `AUTO_SHUTDOWN=1` 自动 `/usr/bin/shutdown`。
- [ ] 代码不再打包上传：直接 `git clone https://github.com/Hana-ame/illustrious-lora-pipeline.git /root/autodl-tmp/tsukiyo_run`；开机后先在终端 `read -rsp 'HF token: ' HF_TOKEN; echo; export HF_TOKEN`（或 `HF_TOKEN_FILE`），再跑 `bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh`（默认 `RANKS="32 64 128"`、每 rank `EPOCHS=10` 并逐轮画图/拼图/样本同步留档，每个 LoRA 生成即上传 HF `Hana-ame/anima-tsukiyo-lora`；`RANKS=32 EPOCHS=1` 可冒烟，`RANKS=32` 只跑 32；`AUTO_SHUTDOWN=1` 全部成功后自动关机）。`cloud_bootstrap.sh` 会优先把文件存储里的核心模型复制到本地盘并校验，缺失才走 hf-mirror 下载。
- [ ] `run_rank_sweep.sh`/`run_epoch_comparison.sh`（及 AutoDL wrapper）会逐 rank、逐 epoch 停训续训，日志/state 不要删；中断后直接重跑同一 wrapper 命令即可续跑（详见第 5 节），不要删除 `outputs/rank_sweep/rank_<n>/lora/*-state` / `*-state.prev`；进度看各 rank 的 `samples/pipeline.log`。LoRA 生成即上传 HuggingFace（`HF_TOKEN`/`HF_TOKEN_FILE` 由运行环境提供，绝不写进仓库），同步默认排除 `*.safetensors` LoRA 与 `*-state*` 且按 19GB 全盘预算拦截（不碰 20GB 免费上限）。
- [ ] 文件名必须保留 `<timeflag>_<seed>.png` 格式，否则笛卡尔积检测器会报 `unparsed`。
- [ ] 数据集和模型文件不进 git（`upload_staging/` 也不要提交）；代码改动前先在 `messages/` 写声明。