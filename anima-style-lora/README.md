# Anima 2B — Tsukiyo 画师风格 LoRA

训练底模：`Anima-Base v1.0`（Civitai 2458426 / HF `circlestone-labs/Anima`）
训练数据：[Artist] Tsukiyo 画集（e-hentai gid `3079737` / token `f615f34ce7`，435 页），逐张通过图片页的 **Download original** 入口下载原图。
触发词：`tsukiyo_style`

人读版执行计划：[PLAN.md](PLAN.md)（同步自 https://text.is/84KPY）

> 本地 GTX 750 Ti 2GB 不能训练（Anima 需要 bf16，实测峰值 ~11GB 级；16GB 卡是底线，24GB 更稳）。本目录已经把**数据、模型、打标、训练配置、云机脚本**准备好；AutoDL 上代码直接 GitHub clone 到本地数据盘 `/root/autodl-tmp/tsukiyo_run`，文件存储只放模型、加密数据包与输出备份（见 [docs/autodl_deployment.md](docs/autodl_deployment.md)）。

## 已完成内容

| 项目 | 路径 | 说明 |
|---|---|---|
| 原始原图（435 张） | `data/00_raw_original/` | 图片页 `Download original`；无该链接的页面回退到页面主图 `#img`（`xres=org` 即原图）；下载清单/校验见 `data/.state/ehentai_originals_manifest.json` |
| 训练图集 | `data/01_dataset/` | 统一重命名 `tsukiyo_001.ext …`，保留原格式；逐张同名 `.txt` 字幕 |
| 字幕 | `data/01_dataset/tsukiyo_*.txt` | WD14 EVA02-Large v3 自动打标（general 标签，阈值 0.35，最多 40 个，去角色/分级标签），首词固定 `tsukiyo_style` |
| 数据集配置 | `data/training/dataset.toml` | resolution 1024×1024（整数），bucket 512–1536 step 64，batch 1，`num_repeats=1`，`shuffle_caption=false`；`caption_dropout_rate` 已移除（与 `--cache_text_encoder_outputs` 冲突） |
| 统计/报告 | `data/01_dataset/_dataset_stats.json`、`_tag_report.csv`、`_tag_freq.txt` | 分辨率、方向、重复、打标结果 |
| 官方 Anima 训练三件套 | `models/diffusion_models/anima-base-v1.0.safetensors`<br>`models/text_encoders/qwen_3_06b_base.safetensors`<br>`models/vae/qwen_image_vae.safetensors` | SHA256 已校验，与 HF `circlestone-labs/Anima` 一致 |
| WAI-ANIMA v1.0（出图/测试用） | `models/diffusion_models/WAI-ANIMA1.safetensors` | 与 Civitai 2544636 / version 2983680 的 `WAI-ANIMA1.safetensors` SHA256 一致 |
| WD14 打标模型 | `models/wd14/model.onnx`、`selected_tags.csv` | 仅重新打标时需要；训练不需要 |
| 训练入口 | `scripts/train_anima_lora.sh` + `configs/train.env` | 官方 `kohya-ss/sd-scripts` 的 `anima_train_network.py`（不是 SDXL 的脚本） |
| 云机一键启动 | `scripts/autodl_oneclick.sh`、`scripts/cloud_bootstrap.sh`、`scripts/setup_sd_scripts.sh` | 一个脚本：解密数据集到本地盘 → PyTorch≥2.5/CUDA → dataset-only 预检 → 固定 commit sd-scripts 与依赖 → 优先从文件存储复制核心模型并校验（缺则 hf-mirror 下载）→ 全量预检失败即停 → 默认按 `RANKS="32 64 128"` 顺序跑 rank sweep（每 rank `EPOCHS=10` 完整 0–10，逐轮生成样本/拼图并同步留档；每个 LoRA checkpoint 生成即上传 HuggingFace；`RANKS=32 EPOCHS=1` 可快速冒烟）；默认跳过 WAI |
| AutoDL 适配 | `scripts/autodl_*.sh`、`scripts/upload_lora_to_hf.*`、`docs/autodl_deployment.md` | 代码走 GitHub clone（文件存储不放代码包）、本地盘守卫、HF/TMP 缓存到数据盘、每 epoch 同步样本回文件存储（LoRA 上传 HF，自动对上传进程加载 AutoDL 学术加速代理，不写入 20GB 文件存储）、可选自动关机 |
| 预检 | `scripts/verify_assets.py` | 校验 435 张图、字幕、模型大小/SHA256、dataset.toml |

## 云端开训（AutoDL 适配）

> 依据 2026-12-28 全量读取的 AutoDL 帮助文档（93 页）适配；完整检查清单见 [docs/autodl_deployment.md](docs/autodl_deployment.md)。**默认按 `RANKS="32 64 128"` 顺序扫 rank：每个 rank 跑完整 epoch 00–10（每轮训练后立即把编号 LoRA checkpoint 上传到 HuggingFace 私有仓库 `Hana-ame/anima-tsukiyo-lora`，再生成 48 张样本图、拼出该轮 `epoch_XX_weight_sweep.jpg` 并同步文件存储留档，再进下一轮；全部结束检查 488 格）。rank/alpha 均默认=32/64/128 对应值，LR=2e-5，保存精度 bf16。LoRA 默认不写入 20GB 的 `/root/autodl-fs`，只在本地 50GB 盘留一份用于续跑/出图。需要先压测可显式 `RANKS=32 EPOCHS=1` 冒烟；HF token 从运行环境的 `HF_TOKEN` / `HF_TOKEN_FILE` 或 HF token 存储读取（不写进仓库）。**

关键约束（官方文档）：
- `/root/autodl-fs`：网络共享存储，可靠、实例释放后仍在，但 IO 一般、小文件慢、20GB 内免费（超出 ¥0.01/GB/日），**只放模型/加密数据包/输出备份**，不在上面解压或训练；账号连续 3 个月未登录或欠费 >50 元会被清空。
- `/root/autodl-tmp`：本地数据盘，默认 50GB 免费、快，但无冗余、不承诺可靠性；**训练工作目录、模型、数据集、输出都放这里**；付费扩容约 ¥0.0066/GB/日，关机也计到缩容/释放。
- 普通容器连续关机 **15 天**释放并清空全部数据，不可恢复；训练完点“关机”（保留数据 15 天、停止 GPU 计费），别点“释放”。
- 按量计费从开机到关机按秒计（最低 0.01 元），**GPU 空转也计费**；无卡模式 ¥0.1/小时（不是免费，且会释放 GPU）。3090 24GB 是官方“性价比首选”，参考约 ¥1.7/小时，以控制台实时价/会员价为准。
- **合规红线**：AutoDL 服务协议 4.2.7 禁止散布淫秽、色情内容，4.3.1 禁止侵害知识产权，6.1/6.2 要求数据合法且有授权；5.3 规定违规可封号、终止服务，预缴费用可作违约金、数据可被清空。LUKS 只防静态泄露、不等于合规；**本 AutoDL 流程只跑有权使用且平台合规的数据，Pixiv 补充 LUKS 不进入 AutoDL 流程**（见文末）。

镜像选带 **PyTorch 2.5.1 + Python 3.12 + CUDA 12.4** 的 AutoDL 镜像；GPU 选 **vGPU-32GB / 3090 24GB ×1**（备选 4090 24GB；A4000 16GB 是底线、可能 OOM）。**文件存储不放任何代码包**：代码直接 GitHub clone；文件存储只留核心三模型、加密数据集 `tsukiyo_dataset_encrypted.7z`、`SHA256SUMS.txt` 和训练后的 outputs 备份。实例内（JupyterLab 终端或 `screen`/`tmux`）clone 后只跑一个脚本：

```bash
# 1) 按 AutoDL 官方文档先开启学术加速（GitHub clone 前）
source /etc/network_turbo
git clone --depth 1 https://github.com/Hana-ame/illustrious-lora-pipeline.git /root/autodl-tmp/tsukiyo_run
# 2) 单脚本完成：解密数据集到本地盘 → bootstrap → 默认 RANKS="32 64 128"、每 rank EPOCHS=10；每个 LoRA 生成即上传 HuggingFace，样本逐轮归档到文件存储（LoRA 不进 20GB 文件存储）
#    先在当前终端提供 HF token（不落盘/不进仓库，二选一）：
read -rsp 'HF token: ' HF_TOKEN; echo; export HF_TOKEN   # 或 export HF_TOKEN_FILE=/root/autodl-tmp/hf_token
bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
# 3) 可选：全部 rank 成功后自动关机（默认就是 32→64→128 完整跑；想先冒烟用 RANKS=32 EPOCHS=1；只跑 32 用 RANKS=32）
RANKS="32 64 128" EPOCHS=10 AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
```

- **学术加速（官方《学术资源加速》文档）**：在实例终端访问 GitHub 前先 `source /etc/network_turbo`；使用完建议 `unset http_proxy && unset https_proxy`，避免影响正常网络。`autodl_oneclick.sh` 在 clone/update 仓库前会自动 `source /etc/network_turbo`，`setup_sd_scripts.sh` 在拉取 sd-scripts 的 GitHub fetch/clone 前自动加载、clone 完成后在 pip 安装前取消代理（`AUTODL_USE_TURBO=0` 可关闭）。
- `scripts/autodl_oneclick.sh` 会自动从 `/root/autodl-fs/tsukiyo_dataset_encrypted.7z` 解密解压到本地盘（已存在则跳过；缺 `7z` 自动安装 p7zip-full；密码交互式隐藏输入，也支持 `DATASET_7Z_PASSWORD_FILE` / `DATASET_7Z_PASSWORD`），随后调 `cloud_bootstrap.sh` 并进入 `autodl_run_epoch_comparison.sh`；默认 `RANKS="32 64 128"`、`EPOCHS=10`（每 rank 完整 0–10 逐轮留图归档），默认 `HF_UPLOAD_LORA=1` 把每个 LoRA 立即上传 HuggingFace（默认私有仓库 `Hana-ame/anima-tsukiyo-lora`，可用 `HF_LORA_REPO` 改；token 从运行环境读取，不写入仓库），LoRA 不再镜像到文件存储；可透传 `RANKS` / `EPOCHS` / `AUTO_SHUTDOWN` 等变量；`RANKS=32 EPOCHS=1` 可先冒烟，`RANKS=32` 只跑 32。
- `scripts/run_rank_sweep.sh` 按 `RANKS` 顺序执行 `run_epoch_comparison.sh`：每个 rank 使用 `alpha=rank`、`lr=LEARNING_RATE`，输出与样本完全隔离在 `outputs/rank_sweep/rank_<n>/{lora,samples}/`（重跑同一命令按 rank/epoch 断点续跑；`RANKS="64 128"` 可跳过已完成的 32）。
- `scripts/autodl_run_epoch_comparison.sh` 会拒绝在 `/root/autodl-fs` 或 30GB 系统盘运行，自动把 `HF_HOME`/`TMPDIR` 指到 `/root/autodl-tmp/cache`，检查本地盘余量；默认 `HF_UPLOAD_LORA=1`，启动前先执行 `upload_lora_to_hf.sh --check` 验证 token 与仓库；每个 epoch 的编号 checkpoint 与最后 epoch 的无编号 checkpoint 在生成后立即上传（远端 size 校验通过才继续；失败 exit 13 保留本地副本可重试），随后才生成该轮样本；`AUTODL_SYNC_LORAS=0` 默认开启，`/root/autodl-fs/tsukiyo_outputs/` 只同步样本/拼图/报告，`*.safetensors` 与 `*-state*` 都不写入 20GB 文件存储；同步前仍做配额预估，整个文件存储超过 `AUTODL_FS_BUDGET_GB=19`GB 拒绝复制；`AUTODL_SYNC_STATES=1` 可打开 state 同步，`HF_UPLOAD_LORA=0` 可关闭 HF 上传并回退为把 LoRA 同步到文件存储（注意 20GB 配额）；失败时即使没开自动关机也会尝试把已有输出同步回去。
- `scripts/cloud_bootstrap.sh` 先跑 `verify_assets.py --dataset-only` 再准备模型：优先从 `/root/autodl-fs` 复制同名核心模型到本地盘并校验大小/SHA256（符合官方“文件存储存重要数据、训练前拷到本地盘”的建议），文件存储缺失/损坏时才从 `hf-mirror.com` 下载；默认只下三件套（约 5.6GB），WAI-ANIMA1 需 `INCLUDE_WAI=1`；末尾全量 `verify_assets.py` 失败直接退出，不带着错误配置开卡训练。
- 产出：每个 rank 独立目录 `outputs/rank_sweep/rank_<n>/lora/tsukiyo_style_anima_v1_r<n>-000001.safetensors` … `-000010.safetensors`（逐 epoch 快照，bf16 保存约 92/184/368MB per file for 32/64/128）以及无编号最终模型 `<output_name>.safetensors`；这些 LoRA 逐个上传到 `HF_LORA_REPO`（默认 `Hana-ame/anima-tsukiyo-lora`，私有）的 `rank_<n>/<filename>`，默认不镜像到 `/root/autodl-fs`，只在本地 50GB 盘保留一份用于续跑/重采样；评测图/拼图/488 格 `cartesian_report.json` 在 `outputs/rank_sweep/rank_<n>/samples/` 并同步到文件存储；中断复原见下文。核心逐 epoch 脚本仍是 `scripts/run_epoch_comparison.sh`，但 AutoDL 上建议始终走 `autodl_oneclick.sh` / `autodl_run_epoch_comparison.sh`。

**时间/成本估算**：不要沿用旧固定估算。默认 3 个 rank ×（435 张 × 10 epoch = 4350 step）+ 3×488 张评测图（每 rank 8 基线 + 10×48；出图可能占大头），总训练步数和费用约为单 rank 的 3 倍；如先 `RANKS=32 EPOCHS=1` 冒烟，记录真实 `s/it` 与单张出图耗时，再按 3090 实时时价（参考 ¥1.7/h）估算。无卡模式 ¥0.1/h，不能用于 GPU 训练。先只跑 rank 32 用 `RANKS=32`，结果不够再 `RANKS="64 128"` 续跑。

## 可调参数（`configs/train.env`）

- `MAX_TRAIN_EPOCHS`（默认 10）：435 张 × 10 = 4350 步（每个 rank 独立跑 10 epoch）；主入口逐 epoch 训练并保留 1–10 每轮 checkpoint，可从中回退选最优 epoch，不必预先押注某一轮。
- `NETWORK_DIM` / `NETWORK_ALPHA`（默认 32 / 32）：Anima 官方模型卡建议 rank 32 从 LR `2e-5` 起步、只训练 UNet/DiT、不训 LLM adapter；画风 LoRA 采用 `alpha=dim`（缩放 1.0）。单 rank 文件 bf16 约 92MB（rank32）/184MB（rank64）/368MB（rank128），FP32 翻倍。
- `LEARNING_RATE`（默认 2e-5）：Anima 对高 LR 敏感，不要沿用 SDXL 的 1e-4；需要调整只用环境变量覆盖或改 `configs/train.env`。
- `SAVE_PRECISION`（默认 bf16）：`--save_precision bf16` 把 LoRA 文件体积减半，训练本身仍由 `MIXED_PRECISION=bf16` 控制；设为空可回到 sd-scripts 默认 FP32。
- `RANKS`（默认 `32 64 128`）：`scripts/run_rank_sweep.sh` 依次训练的 rank 列表；每个 rank `alpha=rank`、独立 `outputs/rank_sweep/rank_<n>/{lora,samples}/`。`RANKS=32` 只跑 32，`RANKS="64 128"` 跳过 32 续跑后续 rank；非法/重复 rank 会直接拒绝。
- `HF_UPLOAD_LORA`（默认 1）：每个 LoRA checkpoint 生成后立即上传 HuggingFace；启动前用 `upload_lora_to_hf.sh --check` 预检 token/仓库，失败 exit 13 不进入训练。`HF_LORA_REPO`（默认 `Hana-ame/anima-tsukiyo-lora`）、`HF_LORA_PRIVATE=1`、`HF_LORA_REPO_TYPE=model`；token 从 `HF_TOKEN` / `HF_TOKEN_FILE` / `HF_HOME/token` / `~/.cache/huggingface/token` 读取，永不写入仓库或日志。上传远端同 size 会幂等跳过。
- `AUTODL_SYNC_LORAS`（默认在 HF 上传开启时为 0）：是否把 `*.safetensors` LoRA 镜像到 `/root/autodl-fs`；默认 0（只传 HF，不占 20GB）；`HF_UPLOAD_LORA=0` 时回退为 1。
- `GRADIENT_CHECKPOINTING_SKIP_BLOCKS`（默认 0）：16GB 卡可试 7（约 +3GB 显存，略快），OOM 就回 0。
- `BLOCKS_TO_SWAP`（默认 0）：实在 OOM 才设 >0（CPU↔GPU 换块，会变慢）。
- `QWEN_IMAGE_VAE_2D=1`：官方推荐的 2D VAE 路径，缓存更快、VAE 峰值显存约 1/3。
- `ATTN_MODE`（默认 torch）：不额外装 xformers/flash-attn；想更快可在装好 `flash-attn` 后改 `flash`。
- 重打标/改标注：`python scripts/tag_wd14.py`（本地已装 onnxruntime；改阈值 `--threshold`/`--max-tags`）。当前 `dataset.toml` 已移除 `caption_dropout_rate`（与 `--cache_text_encoder_outputs` 冲突），改 dataset.toml 后建议重新跑预检再训练。

## 重要注意事项

- **必须 bf16**：fp16 在 Anima 上会 NaN；`--fp8_base` 对 Anima 不支持（会被脚本忽略/警告）。
- `--cache_text_encoder_outputs` 与 `shuffle_caption`、`caption_tag_dropout_rate`、`token_warmup_step`、`caption_dropout_rate>0` 互斥；本项目 `dataset.toml` 已设 `shuffle_caption=false` 且移除了 `caption_dropout_rate`（预检脚本会拦截 >0 的配置）。
- 已开 `--cache_latents_to_disk` + `--cache_text_encoder_outputs_to_disk`：以前每个 epoch 起步都要重编 435 张图的 latent（VAE 逐张 ~2 张/秒，3m45s，GPU 利用率均值只剩 ~30%）；to_disk 后 npz 落盘，下一个 epoch 起起步 ~45s（2026-12-28 实测，详见 [docs/gpu_usage_epoch_startup.md](docs/gpu_usage_epoch_startup.md)）。第一次开 to_disk 的那个 epoch 仍要付一次全量编码。
- 训练用 `anima_train_network.py` + `--network_module networks.lora_anima`，**不是** SDXL/Illustrious 的 `sdxl_train_network.py`。
- 出图验证：ComfyUI 用 Anima 工作流加载 `anima-base-v1.0.safetensors`（或 `WAI-ANIMA1.safetensors`）+ Qwen3 TE + Qwen-Image VAE，挂 `outputs/rank_sweep/rank_32/lora/tsukiyo_style_anima_v1_r32.safetensors`（或对应 rank/epoch checkpoint；也可从 HuggingFace 私有仓库 `Hana-ame/anima-tsukiyo-lora` 的 `rank_<n>/<filename>` 下载），提示词以 `tsukiyo_style, 1girl, solo, ...` 开头；若用 WAI-ANIMA 出图，验证风格泛化更直观。
- 数据来源为 e-hentai 画师画集，仅用于个人本地/自控环境/合规租卡训练，勿再分发原图或模型；在 AutoDL 上仅运行你有权使用且平台条款允许的数据（详见 AutoDL 合规说明）。
- `data/00_raw_original/` 原图保留不动；`data/01_dataset/` 是训练用规范化副本（去重/跳过损坏/过小图，详见 `_dataset_stats.json`）。
- 本机（Windows）仅完成数据/模型准备，未在本地跑训练；本地验证脚本：`python scripts/verify_assets.py --skip-hash`。

## Epoch 0–10 对比实验流程（全笛卡尔积）

固定评测提示词在 `configs/eval_prompts.txt`（4 个 prompt × 2 个 seed = 8 条 prompt/seed，832×1216，30 步，guidance 4.5，flow_shift 5.0），每次都用同一套 prompt/seed 生成，便于对比无 LoRA（epoch 00）与 epoch 1–10 的差异。

```bash
# AutoDL 上从仓库根目录解析脚本路径执行（wrapper 自动同步输出回文件存储）
# 默认单脚本即 RANKS="32 64 128"、每 rank EPOCHS=10 完整 0–10 并逐轮画图/拼图归档；
# 可选先冒烟：RANKS=32 EPOCHS=1 bash ...；只跑单 rank：RANKS=32 bash ...
bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
```

脚本会按 `RANKS` 顺序自动化（每 rank 完全隔离在 `outputs/rank_sweep/rank_<n>/`）：先生成 `samples/epoch_00_baseline`（无 LoRA 基线，8 张）并同步样本留档 → 第 1 个 epoch 训练完成后立即把编号 LoRA checkpoint 上传到 HuggingFace（失败会停止并保留本地副本）→ 生成 `samples/epoch_01` 的 48 张全组合图，立即重建 `epoch_01_weight_sweep.jpg` 并把样本同步留档（LoRA 本身不进 20GB 文件存储）→ 用 `--save_state`/`--resume` 续训第 2…10 个 epoch，每完成一个 epoch 立即上传 LoRA、生成该 epoch 的 48 张全组合图、该轮拼图并同步样本归档 → 最后再上传无编号最终模型、重建跨 epoch 拼图 `samples/epoch_00-10_compare.jpg` 并检查 488 格完整性 → 进入下一个 rank。**LoRA（3 rank 各 11 个文件，约 7.1GB）留本地 50GB 盘并逐一上传 HF，不写入 20GB 文件存储。**

**10 epoch 全笛卡尔积方案（每个 rank 各一份）**：`epoch(1–10) × weight(0.2/0.4/0.6/0.8/1.0/1.2) × prompt/seed(8 条)` = 每个 epoch `48` 张、10 个 epoch `480` 张；加上 `epoch_00_baseline` 的 8 张基线，**每个 rank 总计 488 张**（默认 3 个 rank 共 1464 张）。每个组合恰好一张图：

- `outputs/rank_sweep/rank_<n>/samples/epoch_00_baseline/`：无 LoRA 基线，8 张（8 条 prompt/seed）
- `outputs/rank_sweep/rank_<n>/samples/epoch_XX/weights/w_0.20/` … `w_1.20/`：每个权重目录 8 张（全 8 条 prompt/seed），每个 epoch 共 6×8=48 张
- `outputs/rank_sweep/rank_<n>/samples/epoch_XX/epoch_XX_weight_sweep.jpg`：该 epoch 权重对比拼图（7 行=base + 6 权重 × 8 列=8 个 prompt/seed）
- `outputs/rank_sweep/rank_<n>/samples/epoch_00-10_compare.jpg`：跨 epoch 对比拼图（11 行=base + epoch1–10 × 8 列，统一取权重 1.00）
- `outputs/rank_sweep/rank_<n>/samples/cartesian_report.json`：488 个格子的完整性检测报告
- `outputs/rank_sweep/rank_<n>/samples/pipeline.log`：带时间戳的启动/续跑/epoch 阶段日志，用于查看中断停在哪一步

### 中断复原（断点续跑）

SSH 断开、Ctrl-C 或机器重启后，**在 AutoDL 上直接重新执行 `bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh`（或只跑 wrapper；本地/自控环境用 `bash scripts/run_epoch_comparison.sh`）即可**，不要删除各 rank 的 `*-state`、`*-state.prev` 或已经生成的编号 checkpoint。默认 `RANKS=32 64 128` 会逐 rank 检查：已完成的 rank/epoch 自动跳过并从下一步继续，未完成的 rank 从自己的 state 续跑。脚本会自动：

- 校验编号 checkpoint（safetensors 头/连续 data_offsets/数据长度 + `ss_epoch` 匹配）→ 通过就跳过该 epoch 训练；
- 训练中断在 epoch 1 → 从头重跑（旧的 state 与 `.prev` 备份一起移到 `.stale`）；中断在 epoch e≥2 → 校验 state 目录（`train_state.json` 的 `current_epoch == e-1`，且 `model.safetensors`、`optimizer.bin`、`scheduler.bin`、`random_states_0.pkl` 均存在且未截断）后 `--resume` 继续；state 写入中断时从 `*-state.prev` 原子恢复；备份 state 时先复制到临时目录校验通过再原子替换，且不会覆盖已经有效的备份；
- 训练完成且 state 已推进到 epoch e，但编号快照缺失 → 用无编号 `<output_name>.safetensors`（校验 `ss_epoch == e`）原子补回；若只有无编号 checkpoint 而 state 未到 e（保存中途崩溃的边界），则从 `.prev` 恢复并重训该 epoch，不会误跳过；
- 样本目录中 8 个 seed 齐全、每张图片都能用 Pillow 完整解码且尺寸为 832×1216 → 跳过；缺图/截断/尺寸不符/重复 → 清空该目录后重生成，避免重复 seed；
- 每个 epoch 的 48 张样本和 `epoch_XX_weight_sweep.jpg` 生成后立即把**样本**镜像到文件存储（LoRA 默认不上传文件存储，走 HF；`*-state`/`*-state.prev` 只留本地盘）；同步前做全盘配额预估，默认整个 `/root/autodl-fs` 超过 19GB 就直接拒绝并报错，防止碰到 20GB 免费上限；末尾再重建全量拼图和 488 格笛卡尔积报告（拼图失败会直接报错，不再静默继续）；`outputs/.run_epoch_comparison.lock` 防两个主入口同时跑，锁 fd 不会被子进程继承；锁冲突使用专用退出码 75（与训练脚本 1–15 常规退出码区分，AutoDL wrapper 不会因此触发失败同步或自动关机）；只在 `LR_SCHEDULER=constant` 时允许逐 epoch 续训（其它调度器会丢调度进度，直接拒绝运行）。
- **HuggingFace 上传**：`HF_UPLOAD_LORA=1` 时在训练开始前预检 token/仓库，每轮编号 checkpoint 与最终无编号 checkpoint 生成后立即上传到 `HF_LORA_REPO` 的 `rank_<n>/<filename>`（`scripts/upload_lora_to_hf.py`；`HF_TOKEN` / `HF_TOKEN_FILE` / HF token 存储由运行环境提供，不落仓库/日志）；上传失败退出码 13 且保留本地副本，重跑会续传/幂等跳过（远端 size 与本地一致时不重复上传）。
- AutoDL wrapper 对信号中断（Ctrl-C/SIGTERM/SIGHUP）按非零失败处理（rc=130/143/129），不会误把中断当成成功去触发 `AUTO_SHUTDOWN=1`；若开启 `AUTO_SHUTDOWN_ON_ERROR=1`，中断会先尝试同步已有输出再关机。

主轴（rank 32/64/128 顺序扫描）完成后，可选超参探索（学习率、caption dropout、优化器等）见 `FROM_SCRATCH.md` 第 7.5 节。

单独运行权重扫描：

```bash
# 以 rank 32 为例（其他 rank 把 rank_32 换成 rank_64 / rank_128）
bash scripts/generate_weight_sweep.sh outputs/rank_sweep/rank_32/samples/epoch_01/weights outputs/rank_sweep/rank_32/lora/tsukiyo_style_anima_v1_r32-000001.safetensors
# 自定义权重列表（也可在 configs/train.env 里改 WEIGHT_SWEEP）
bash scripts/generate_weight_sweep.sh outputs/rank_sweep/rank_32/samples/epoch_01/weights <ckpt> 0.3 0.5 0.7 1.0
# 单张/指定权重生成
bash scripts/generate_anima_samples.sh outputs/rank_sweep/rank_32/samples/test_w08 <ckpt> 0.8
# 重新拼权重对比图
python scripts/make_weight_grid.py outputs/rank_sweep/rank_32/samples
# 笛卡尔积完整性检测（epoch × 权重 × prompt/seed）
python scripts/check_sweep_cartesian.py outputs/rank_sweep/rank_32/samples
```

`check_sweep_cartesian.py` 会按 active 配置检查完整笛卡尔积：`epoch_00_baseline` 对应 `eval_prompts.txt` 全部 8 个 seed；每个 `epoch_XX/weights/w_XX` 都对应 `eval_prompts.txt` 全部 8 个 seed（6 个权重全查）；每个 rank 10 epoch 共 488 格。缺失、重复、多余图片/目录、无法解析 seed、空文件/截断/无法解码或尺寸不符的图片都会报 FAIL，并写该 rank 的 `samples/cartesian_report.json`；`run_epoch_comparison.sh` 末尾也会自动跑一次。

单独运行单个 rank；或直接手动单 epoch：

```bash
bash scripts/run_epoch_comparison.sh        # 默认单 rank：outputs/tsukiyo_style_lora + outputs/samples（不经过 run_rank_sweep.sh）
# 或走 rank sweep（默认 32 64 128；可只选一个）
RANKS=32 bash scripts/run_rank_sweep.sh
bash scripts/generate_anima_samples.sh outputs/samples/epoch_00_baseline
# 单个 epoch 训练（手动时 OUTPUT_DIR/OUTPUT_NAME 沿用默认单 rank 目录）：
INITIAL_EPOCH=1 MAX_TRAIN_EPOCHS=1 SNAPSHOT_EPOCH_CKPT=1 SAVE_EVERY_N_EPOCHS=1 SAVE_STATE=1 bash scripts/train_anima_lora.sh
# 续训下一个 epoch（必须用 RESUME 状态目录，不能只加载 LoRA 权重）：
RESUME="$PWD/outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-state" INITIAL_EPOCH=2 MAX_TRAIN_EPOCHS=2 SNAPSHOT_EPOCH_CKPT=1 SAVE_EVERY_N_EPOCHS=1 SAVE_STATE=1 bash scripts/train_anima_lora.sh
bash scripts/generate_anima_samples.sh outputs/samples/epoch_01/weights/w_1.00 outputs/tsukiyo_style_lora/tsukiyo_style_anima_v1-000001.safetensors 1.0
```

逐 epoch 续训时，`RESUME` 指向的 `*-state` 目录恢复 model / optimizer / LR scheduler / Python、torch、CUDA、numpy RNG 状态；`INITIAL_EPOCH` 指定本次训练的 epoch 序号（1-based），`SNAPSHOT_EPOCH_CKPT=1` 会生成该 epoch 的 `*-00000e.safetensors`。只把上一轮 LoRA 权重作为 `--network_weights` 继续训练不等价，因为优化器动量、LR 调度器和随机状态会重置。

样本目录：每个 rank 的 488 张全笛卡尔积图约 0.8–1.2 GB，3 rank 合计约 2.4–3.6 GB；训练 wrapper 会把 `outputs/` 中的**样本**镜像到 `/root/autodl-fs/tsukiyo_outputs/`（`*.safetensors` LoRA 默认不进文件存储，走 HF 上传；`*-state` 也留本地盘；同步前按全盘 19GB 预算拦截，绝不传超 20GB），确认本地下载/备份完成后才考虑清理云端临时目录；训练检查点和 state 保留在云端本地盘（关机后数据保留 15 天），方便继续加 epoch。rank 32/64/128 默认 bf16 LoRA 约 7.1GB（每个 rank 11 个文件：10 个编号 + 1 个无编号最终）留在本地 50GB 盘并逐个上传 HF；文件存储只有样本约 2.4–3.6GB + 现有模型/数据集约 7GB ≈ **9.4–10.6GB < 20GB**（另有 19GB 硬预算拦截）。上传确认后若不再需要本地重采样/续跑，可手动删除已上传的本地 LoRA 副本进一步释放本地盘；`/root/autodl-fs` 本来就不会收到 LoRA。

## Pixiv 补充数据（LUKS 镜像，仅本地/自控环境）

> **AutoDL 合规红线（2026-12-28 全量读官方文档后补）**：AutoDL 服务协议 4.2.7 禁止散布淫秽、色情内容，4.3.1 禁止侵害知识产权，6.1/6.2 要求上传数据合法且有授权，5.3 规定违规可封号/终止服务、预缴费用可作违约金并清空数据。LUKS 只防静态泄露，不等于平台合规。**本项目的 AutoDL 适配流程默认不把此 LUKS 镜像解开或并入训练集**；只在本地/自控 GPU 环境使用；已上传到 AutoDL 文件存储的 `tsukiyo_pixiv_supplement_luks.img` 请自行评估是否删除。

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