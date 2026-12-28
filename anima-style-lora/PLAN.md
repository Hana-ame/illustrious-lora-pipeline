# Anima 2B Tsukiyo 画风 LoRA — 执行计划（人读版）

> 来源：[https://text.is/84KPY](https://text.is/84KPY)（2026-12-28 更新版同步）
> 更细的逐项 TODO / 命令见 [FROM_SCRATCH.md](FROM_SCRATCH.md)；AutoDL 部署清单见 [docs/autodl_deployment.md](docs/autodl_deployment.md)。

# 0. 筹备阶段（2026-12-28 更新）

- 调查了三家候选模型：Nova Anime XL IL v19.0 / WAI-Illustrious-SDXL v17.0 / Anima 2B；后定案单独走 Anima 2B 路线。
- 调查了 LoRA 训练 cost：旧的 5 epoch 估算已过时；当前方案是按 `RANKS="32 64 128"` 顺序各跑 10 epoch（每 rank 4350 step，合计 13050 step）+ 每 rank 488 张评测图（8 基线 + 10×48，合计 1464 张）；默认单脚本完整跑并逐轮归档；如需先压测可显式 `RANKS=32 EPOCHS=1` 冒烟，按真实 s/it 和出图耗时重算，不要用旧 3–5 元估算。想先省钱可 `RANKS=32` 只跑 32，再决定是否 `RANKS="64 128"` 续跑。
- 调查了各家显卡价格；AutoDL 选 vGPU-32GB（魔改 4080/4080S 32GB，单实例独占 GPU，不是共享切分；约 ¥1.66/时，以控制台实时价为准）。
- 让 AI 写了流程：已产出 README.md / FROM_SCRATCH.md / docs/autodl_deployment.md，并按 AutoDL 官方全量帮助文档（93 页，2026-12-28）做适配（commit 8dd3122，已推 main）。

# 1. 定案

- 选用 Anima 2B：训练底模用 Anima-Base v1.0（不要用 Aesthetic/Turbo/派生模型当训练底模）。
- 画师 tsukiyo，触发词 tsukiyo_style；主数据集 435 张。
- LoRA 方案：顺序扫 rank `32 64 128`（`NETWORK_DIM=NETWORK_ALPHA=rank`，缩放 1.0），`LEARNING_RATE=2e-5`、AdamW8bit、constant、`SAVE_PRECISION=bf16`、每 epoch 存 checkpoint（rank128 同样逐 epoch 保留）；每生成一个 LoRA checkpoint 立即上传 HuggingFace 私有模型仓库 `Hana-ame/anima-tsukiyo-lora`（`rank_<n>/<filename>`），token 由运行环境提供（`HF_TOKEN`/`HF_TOKEN_FILE`/HF token 存储，不进仓库）；LoRA 默认不写入 20GB 的 `/root/autodl-fs`，只留本地 50GB 盘并上传 HF。参考 Anima 官方模型卡（rank 32 / lr 2e-5 起步、不训 LLM adapter）。
- GPU：AutoDL vGPU-32GB 32GB 显存，¥1.66/时（以实时价为准）；单卡独占。
- 镜像已选：PyTorch 2.5.1 / Python 3.12 / CUDA 12.4（2026-12-28 创建页已确认，1 卡）。
- 存储：本地数据盘默认 50GB 免费；系统盘 30GB；文件存储 20GB 免费（网络共享，慢但可靠，只放模型/加密数据包/输出备份，不放代码包）。
- 计费与留存：按量计费从开机算到关机（GPU 空转也计费）；无卡模式 ¥0.1/时不是免费；普通容器连续关机 15 天释放并清空全部数据，训练完点“关机”不点“释放”。
- 合规红线：AutoDL 服务协议禁止淫秽色情/侵权内容，违规可封号、终止服务，预缴费用可能作为违约金、数据可能被清空；LUKS 加密不等于合规。

# 2. 数据准备

- 训练用图片：ehentai 435 张（data/01_dataset，435 图 + 435 caption）。
- Pixiv 补充：27 张封在 128MB LUKS2+ext4 镜像（本地/自控环境使用，本 AutoDL 流程不并入）。
- 底层模型：Anima-Base v1.0 4.18GB + Qwen3-0.6B 文本编码器 1.19GB + Qwen-Image VAE 253MB；可选 WAI-ANIMA1 4.18GB（默认跳过）。

## 2.1 打标

这里是 AI（WD14 EVA02-Large v3）做的，会漏标，需人工抽查；阈值 0.35，最多 40 个 general tag，首词固定 tsukiyo_style，丢弃 character/rating 标签。

## 2.2 打包

- 使用 gz 或 7z 加密；加密数据集 tsukiyo_dataset_encrypted.7z（约 1.28GB）已上传到 AutoDL 文件存储根目录。
- 尝试 LUKS + Loop 设备：已做 128MB LUKS2 镜像（27 张），本地/自控环境用；AutoDL 上不解锁、不并入。
- 远端只保留数据/模型/备份：核心三模型 + `tsukiyo_dataset_encrypted.7z` + `SHA256SUMS.txt`；**文件存储不放任何代码包**（旧代码包已全部删除），代码直接 GitHub clone。

# 3. 环境准备

- AutoDL：SSH 公钥已配置；实例选 vGPU-32GB；镜像 PyTorch 2.5.1 / Python 3.12 / CUDA 12.4。
- 存储布局：仓库/训练工作目录在本地盘 `/root/autodl-tmp/tsukiyo_run`（其内 `anima-style-lora/` 为项目目录）；模型、解压后的数据集、输出、训练 state 都放本地盘；HF_HOME/TMPDIR 指到 `/root/autodl-tmp/cache`；文件存储 `/root/autodl-fs` 只放模型、加密数据包和**样本**（LoRA 逐个上传 HuggingFace `Hana-ame/anima-tsukiyo-lora`，默认 `AUTODL_SYNC_LORAS=0` 不写 `*.safetensors`；state 默认不同步；总占用 <20GB，同步前有 19GB 硬预算拦截）。
- 镜像调整好之后预定保存：保存镜像只保存系统盘，不保存数据盘；本流程不依赖保存镜像，环境由脚本重建。
- 代码适配：`scripts/autodl_oneclick.sh`（clone/定位仓库 → 解密数据集到本地盘 → bootstrap → 训练 wrapper，默认 EPOCHS=10 完整 0–10 并逐轮留图归档；`EPOCHS=1` 可手动冒烟）、`scripts/autodl_env.sh`（本地盘守卫/缓存/磁盘余量）、`scripts/autodl_run_epoch_comparison.sh`（默认开启 HF 上传，每 epoch 同步样本+可选自动关机）、`scripts/upload_lora_to_hf.py/.sh`（token 运行期提供、上传+远端 size 校验+幂等跳过）、`scripts/autodl_sync_outputs.sh`（样本同步、排除 LoRA/state、19GB guard）、`scripts/cloud_bootstrap.sh`（先预检失败即停、固定 sd-scripts commit、优先从文件存储复制核心模型并校验、缺则 hf-mirror 下载、默认跳过 WAI）、`docs/autodl_deployment.md`。
- 本地验证：7 个 shell 脚本 bash -n 通过；WSL 功能测试 ALL_FUNCTIONAL_TESTS_OK；verify_assets.py --dataset-only 通过（435/435 images、435/435 captions）。

# 4. 上机

- [ ] 确认文件存储有核心三模型 + `tsukiyo_dataset_encrypted.7z` + `SHA256SUMS.txt`，无任何代码包，总占用 <20GB。
- [ ] 创建并开机 vGPU-32GB / 3090 24GB（余额目前 ¥0.00，尚未开机，不会产生费用）。
- [ ] 在实例内（JupyterLab 终端或 screen/tmux）先按官方文档开启学术加速，再 clone 代码到本地盘并只跑一个脚本：
  ```bash
  source /etc/network_turbo
  git clone --depth 1 https://github.com/Hana-ame/illustrious-lora-pipeline.git /root/autodl-tmp/tsukiyo_run
  bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
  ```
  `autodl_oneclick.sh` 会自动：clone/update 前 source `/etc/network_turbo`（GitHub 操作完成后 unset 代理）→ 定位/确认本地盘 → 从 `/root/autodl-fs/tsukiyo_dataset_encrypted.7z` 解密解压 435 图 + 435 字幕到本地盘（已存在跳过；密码交互式隐藏输入）→ `cloud_bootstrap.sh`（空间/PyTorch≥2.5/CUDA → dataset-only 预检 → 固定 commit sd-scripts + 依赖，其中 setup_sd_scripts 的 GitHub fetch/clone 前也会自动加载代理 → 优先从文件存储复制核心三模型到本地盘并校验，缺则 hf-mirror 下载 → 全量预检失败即停）→ 默认 `RANKS="32 64 128"`、`EPOCHS=10` 进入 `autodl_run_epoch_comparison.sh`；每个 rank 独立在 `outputs/rank_sweep/rank_<n>/`，epoch 编号 LoRA 生成即上传 HF（默认私有 `Hana-ame/anima-tsukiyo-lora`，token 从运行环境 `HF_TOKEN`/`HF_TOKEN_FILE` 提供），再生成该轮 48 张样本 + `epoch_XX_weight_sweep.jpg` 并只把样本同步到文件存储（LoRA/state 留本地盘，不占 20GB），再进下一轮。运行前先在终端 `read -rsp 'HF token: ' HF_TOKEN; echo; export HF_TOKEN`。
- [ ] 另开终端跑 `nvidia-smi` 与 `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` 确认 GPU 可见。
- 现状：TODO，尚未在 GPU 上实跑。

# 5. 训练 / 出图

- [ ] （可选）先跑 `RANKS=32 EPOCHS=1` 冒烟（只有显式设置才只跑 1 个 rank 的 1 epoch；默认是全部 rank 完整 10）：
  ```bash
  RANKS=32 EPOCHS=1 bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
  ```
  记录实际 `s/it`、出图耗时、显存峰值；成功后再正常续跑。
- [ ] 完整跑 32→64→128 并留档（默认 EPOCHS=10、RANKS="32 64 128"；每 rank 每轮 LoRA 生成即上传 HF `Hana-ame/anima-tsukiyo-lora` 的 `rank_<n>/<filename>`；每轮 48 张样本 + `epoch_XX_weight_sweep.jpg` 只同步样本到 `/root/autodl-fs/tsukiyo_outputs/`，LoRA 与 state 留本地盘；已完成 rank/epoch 自动跳过，从 state 续跑；全部成功后自动关机）：
  ```bash
  RANKS="32 64 128" EPOCHS=10 AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
  ```
  `AUTO_SHUTDOWN=1` 全部 rank 成功后自动 `/usr/bin/shutdown`；失败时也自动关机需加 `AUTO_SHUTDOWN_ON_ERROR=1`。先只跑 32：`RANKS=32`；之后续跑 64/128：`RANKS="64 128"`。运行前先在终端提供 `HF_TOKEN` 或 `HF_TOKEN_FILE`（token 不写进仓库/文件存储）。
- 训练开始前会跑 `upload_lora_to_hf.sh --check` 预检 token/HF 仓库；每个编号 LoRA 与最终无编号 LoRA 上传并校验远端 size 后，才生成该 epoch 的样本；上传失败 exit 13 且保留本地副本可重跑。epoch 00 基线、以及每 epoch 的样本与本轮拼图生成后都把**样本**同步 `/root/autodl-fs/tsukiyo_outputs/`（不删目标已有文件；`*.safetensors` 与 `*-state` 排除，保持 20GB 内）。
- 笛卡尔积验收：每个 rank 各一份，epoch 00 基线 8 张 + epoch 1–10 × weight(0.2/0.4/0.6/0.8/1.0/1.2) × 8 prompt/seed = 488 张（3 rank 共 1464 张）；输出 `outputs/rank_sweep/rank_<n>/samples/epoch_XX_weight_sweep.jpg`、`epoch_00-10_compare.jpg` 与 `cartesian_report.json`。
- 现状：TODO，尚未在 GPU 上实跑（速度/费用以实测为准，可选 `RANKS=32 EPOCHS=1` 先测）。

# 6. 收尾

- 图片：每 rank 488 张全笛卡尔积样本 + 拼图（3 rank 共 1464 张）；确认已同步到 `/root/autodl-fs/tsukiyo_outputs/` 后再下载到本地。
- LoRA：`outputs/rank_sweep/rank_<n>/lora/tsukiyo_style_anima_v1_r<n>-000001.safetensors` … `-000010.safetensors` 与无编号 `<output_name>.safetensors`（rank 32/64/128 分别约 92/184/368 MB/个，bf16）；每个生成后已上传 HF 私有仓库 `Hana-ame/anima-tsukiyo-lora` 的 `rank_<n>/<filename>`，本地 50GB 盘保留一份用于续跑/重采样；文件存储不存 LoRA；state 只留本地盘。上传确认后如需释放本地盘可手动删除本地已上传 LoRA 副本。
- 关机，不要直接删除实例：训练完先“关机”（停止 GPU 计费，数据保留 15 天）；确认文件已备份且不再续训后，再在控制台“释放”（释放后数据不可恢复，15 天后也会自动释放清空）。
- 收尾前确认文件存储总量 < 20GB（同步脚本默认 19GB 硬预算拦截；文件存储约模型/数据 7GB + 样本 2.4–3.6GB ≈ 9.4–10.6GB；LoRA 约 7.1GB 在本地盘与 HF，不占文件存储）。

# 7. 复盘

- [ ] 记录实际每 epoch 耗时、出图耗时、总费用、OOM/报错
- [ ] 对比 3 个 rank × 10 epoch × 6 权重效果，选最佳 rank/epoch/权重，决定是否加 epoch 或只保留某一 rank
- [ ] 确认远端无代码包/临时文件，文件存储占用 <20GB（同步脚本 19GB 预算拦截）