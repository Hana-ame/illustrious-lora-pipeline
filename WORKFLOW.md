# 完整流程手册 · 角色 LoRA 从租卡到出货

对应原帖流程图：《AI DRAW WORKFLOW BLUEPRINT · 角色 LoRA 炼成全流程指南》（kfmax tid=1088615 第 9 图；Illustrious-XL v2.0 + sd-scripts + Prodigy；作者基线 4070 Ti Super 16GB）。
本手册写的是**这套流水线实际怎么用**：你只需要做「租卡 → 放图 → 改触发词 → 启动」，剩下全自动，最后看验收图、手修几下嘴/手/发卡，出货。

---

## 1. 一张图看全流程

| 步骤 | 对应原图 | 谁做 | 命令 / 脚本 | 产物 |
|---|---|---|---|---|
| 0 租卡、传项目、放素材 | —（补齐） | 你 | 见第 2 节 | `data/00_raw`、`00_official_color`、`00_ref` |
| 1 装环境、下模型（~9GB） | Stage 0 环境 | 自动 | `install.sh` + `scripts/fetch_assets.py` | `vendor/sd-scripts`、`models/` |
| 2 切镜 | Stage A 素材工程 | 自动 | `scripts/split_panels.py` | `data/01_panels` + `_split_report.csv` |
| 3 去重 / 头数 / CCIP | Stage A | 自动（可手挑） | `scripts/dedupe_ccip.py` | `data/02_candidates` + `_report.csv` + `preview.html` |
| 4 彩/黑白分流 + 超分 | Stage A | 自动 | `scripts/upscale.py` | `data/03_selected_color`、`03_selected_manga` |
| 5 WD14 打标 | Stage A 标注 | 自动 | `scripts/tag_wd14.py` | 每图一个同名 `.txt` 字幕 |
| 6 组数据集 | Stage A 配比 | 自动 | `scripts/build_dataset.py` | `data/04_lora_dataset/{color,bw}` + `dataset.toml` |
| 7 训练 v1 → v2 续训 | Stage 训练 | 自动 | `scripts/train.sh v1 / v2` | `data/05_lora_models/*.safetensors` |
| 8 自动验收出图 | Stage B / C / A-B | 自动 | `scripts/generate_eval.py` | `data/06_eval/report.html`、`compare_grid.png` |
| 9 导出成品 + 模型卡 | —（补齐） | 自动 | `scripts/export_lora.py` | `data/05_lora_models/final/` |
| 10 手修：脸/眼/嘴/手/头饰 | Stage D ADetailer | **你**（WebUI） | 见第 6 节 | 最终成图 |
| 11 兜底局部重绘 | Stage E Inpaint | **你**（WebUI） | 见第 6 节 | 最终成图 |

---

## 2. 准备：租卡 + 上传 + 放素材

### 2.1 租哪张卡（2026-12-27 价，AutoDL 按量；**只按 NVIDIA 方案**）

**硬门槛：只支持 NVIDIA CUDA（Ampere 及以上：RTX 30/40/50 系、A 系）。** 本流水线的 sd-scripts 训练、onnxruntime-gpu（WD14 打标）、spandrel（RealESRGAN 超分）、diffusers 验收全部走 CUDA；**AMD（ROCm/HIP）没有现成轮子，别租**；V100/T4/20 系（CC<8.0）不支持 bf16，也会被 `install.sh` / `check_env.py` 直接拒绝。`check_env.py` 会按显存打印对应档位的推荐配置。

| 卡 | 时价 | 跑完 2016 步（bs=2）训练耗时 | 单次训练卡费 | 含装环境/验收约 3h 固定机时后的总账 |
|---|---|---|---|---|
| RTX 3090 24G | ¥1.32/时 | ≈1.1 小时 | ≈¥1.45 | ≈ ¥4.6 |
| RTX 4090 24G | ¥1.88/时 | ≈0.85 小时 | ≈¥1.60 | ≈ ¥6.4 |
| RTX 5090 32G | ¥2.78/时 | ≈0.5 小时 | ≈¥1.39 | ≈ ¥8.9 |

按显存档位调参（默认已适配 24G）：

| 显存档 | 典型卡 | 推荐配置 |
|---|---|---|
| 16GB | A4000 16G / 4070 Ti Super | `GRADIENT_CHECKPOINTING=1`、`BATCH_SIZE=2`（OOM 改 1）、`TRAIN_TEXT_ENCODER=0`、`CACHE_LATENTS=1`、`EVAL_HIRES=1` 能跑但紧；A4000 单价低但慢且易 OOM，只当预算兜底 |
| 24GB | **3090 / 4090** | 默认 `BATCH_SIZE=2 + GRADIENT_CHECKPOINTING=1`；想快可试 `GRADIENT_CHECKPOINTING=0` 或 `BATCH_SIZE=4`（OOM 回退）；`TRAIN_TEXT_ENCODER=1` 可试（显存涨） |
| 32GB | 5090 | 必须 torch ≥2.7 + cu128（`install.sh` 检测到 50 系会自动换 cu128 源；也可手动 `TORCH_INDEX_URL`）；可试 `GC=0 + BATCH_SIZE=4` |

- 结论：**只算训练三张卡单位工作量打平（¥1.26–1.40/3090 等效时）**；把不随卡加速的 3 小时固定机时算进去，3090 最划算。预算紧选 3090 24G；想快点看结果选 4090；5090 只在纯训练阶段能把时价差赚回来。别选 12G 卡（SDXL LoRA 必 OOM），也别租 AMD。
- 平台：AutoDL 生态最全、按秒计费、关机即停 GPU 费；更省可选恒源云 3090 ¥1.08/时、算家云 3090 ¥0.84/时（2026-12-27 快照，同样只选 NVIDIA 卡）。
- 省钱三招：① 先**无卡模式**（¥0.1/时）上传项目+素材、改好配置，再切 GPU 模式开机；② 跑完把 `data/05_lora_models/final/`、`data/06_eval/`、日志拷回本地；③ 记得关机（不用就关，连续关机 15 天实例会被释放）。
- 镜像：选「基础 PyTorch 2.x / CUDA 12」镜像即可（install.sh 自己装 sd-scripts 和依赖）；50 系若镜像没带 torch，install.sh 检测到 50 系会自动用 cu128 源（也可在 `pipeline.env` 的 `TORCH_INDEX_URL` 手动指定）。

### 2.2 上传项目

1. 本地把 `illustrious-lora-pipeline` 整个文件夹压缩上传（或 Git/SCP），解压到 **`/root/autodl-tmp/illustrious-lora-pipeline`**（放数据盘，重启不丢）。
2. 如果没有数据盘（只有 `/root`），也可放 `/root/` 下，但重启可能丢系统盘文件，风险自担。
3. 首次可跑 `python scripts/check_env.py` 看 GPU/显存/磁盘/依赖/资产状态。

### 2.3 放素材（流水线跑之前或跑着的时候放都行）

| 目录 | 放什么 | 说明 |
|---|---|---|
| `data/00_raw/` | 漫画页/多格图（jpg/png/webp） | 流水线自动切镜，每格一个 panel；同一页多角色会一起留下，靠 CCIP 过滤 |
| `data/00_official_color/` | 官方彩图、立绘、单张干净图 | 不切，原样直通；这是彩图的主力 |
| `data/00_ref/` | （可选，但**强烈建议**）同一角色的 3–10 张清晰参考图 | 开启 CCIP 后，和参考图 CCIP 距离 > `CCIP_KEEP_MAX`(0.32) 的候选会被剔除（实测同角色≈0.16、异角色≈0.40） |
| `data/00_pick.txt` | （仅 AUTO_MODE=0 手挑时）一行一个文件名 | 从 `preview.html` 勾选后导出 `manual_pick.txt` 放这里 |

素材量建议：原图流程示例是 ~200–400 张面板级素材（otanashi：彩 13 张 / 黑白 48 张；yumeka：216 图/epoch）。**<30 张会警告**，能跑但别指望质量。彩图太少时彩占比可能到不了 63%，`_dataset_summary.txt` 会如实打印。

---

## 3. 配置：`config/pipeline.env`

改这几项就够（其余保持默认）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `TRIGGER` | `char_lora` | **触发词，必须改成你的角色专属词**（如 `otanashi`）。字幕第一个词就是它（keep_tokens=1 锁死） |
| `AUTO_MODE` | `1` | 1=去重后全收；0=去重后停下等你用 `preview.html` 手挑（见 4.1） |
| `WAIT_FOR_DATA` | `1` | 1=没素材时每 30s 轮询等；0=没素材直接退出（CI/定时任务用） |
| `ENABLE_UPSCALE` | `1` | 1=短边 <1024 的图用 RealESRGAN x4plus_anime_6B 超分，长边 >4096 再缩回 |
| `ENABLE_EVAL` | `1` | 1=训练完自动出验收图 |
| `ENABLE_PROMPT_HELPER` | `0` | 1=用 Qwen3-8B 自动写验收提示词（额外下 5GB GGUF + llama.cpp，约多 5–10 分钟） |
| `CHAR_DESC` | `anime girl` | 仅 ENABLE_PROMPT_HELPER=1 时给 Qwen 的角色描述 |
| `DROP_TAGS` | 空 | 逗号分隔；不想让 WD14 标进字幕的永久特征（发色/瞳色/发饰等，例 `black_hair, long_hair, hair_ornament`），留空=全保留 |
| `TORCH_INDEX_URL` | cu124 | 镜像缺 torch 时 install.sh 用的源；50 系改成 `https://download.pytorch.org/whl/cu128` |
| `MAX_HEADS` | `1` | 单图检测到 >N 个头就剔除（多角色画面） |
| `DEDUP_HAMMING` | `5` | dhash 汉明距离 ≤5 视为重复 |
| `CCIP_KEEP_MAX` | `0.32` | 与参考图 CCIP 距离 > 该值剔除；`data/00_ref` 为空时自动跳过 CCIP |
| `TAG_THRESHOLD` | `0.35` | WD14 标签概率阈值 |
| `TAG_MAX_COUNT` | `50` | 每图最多保留几个 WD14 tag（按概率截断；防 >75 token 被默认截断 + 降噪；0=不限） |
| `CAPTION_SPACES` | `0` | 0=保留 danbooru 下划线（Illustrious 习惯）；1=换成空格 |
| `UPSCALE_MIN_SIDE` / `UPSCALE_MAX_SIDE` | `1024` / `4096` | 超分触发短边 / 长边上限 |
| `COLOR_SAT_RATIO` | `0.06` | 饱和度 >40 的像素占比 ≥ 该值判定为彩图 |
| `EXTRA_TAGS_BW` | `monochrome, greyscale, manga` | 黑白/漫画分区的固定追加标签（彩图则反过来删除这几个） |
| `DATASET_EPOCH_IMAGES` | `252` | 每 epoch 目标图数（原图 otanashi 的 252） |
| `DATASET_COLOR_RATIO` | `0.63` | 彩图目标占比（原图 62–65%） |
| `MAX_REPEATS` | `30` | 单张 repeats 上限（原图彩 12 / 黑白 2） |
| `SHUFFLE_CAPTION` / `KEEP_TOKENS` | `1` / `1` | shuffle_caption 开关（角色 LoRA 触发词不灵时可设 0 做 A/B）/ 锁定字幕最前 N 个 token |
| `CAPTION_DROPOUT` / `TAG_DROPOUT` | `0.05` / `0.0` | 随机丢整条字幕 / 随机丢单个 tag 的概率（增强触发词绑定；要关设 0） |
| `TRAIN_EPOCHS` / `TRAIN_SAVE_EVERY` | `14` / `2` | v1 轮数 / 每 N epoch 存一档 |
| `CONTINUE_EPOCHS` | `2` | v2 续训轮数（0=不续训） |
| `D_COEF` / `CONTINUE_D_COEF` | `0.8` / `0.6` | Prodigy d_coef：v1 / v2 续训 |
| `LORA_DIM` / `LORA_ALPHA` | `32` / `32` | 网络维度 / 缩放 |
| `RESOLUTION` / `MIN_BUCKET` / `MAX_BUCKET` / `BUCKET_STEP` | `1024` / `512` / `1536` / `64` | 分桶（max 1536 是 Illustrious v2.0 官方上限，原图写 2048 已按官方限制收紧） |
| `BATCH_SIZE` / `SEED` | `2` / `42` | 显存不够改 `BATCH_SIZE=1` |
| `CACHE_LATENTS` | `1` | 1=开 `--cache_latents_to_disk`（省显存加速；**不要**开 TE 缓存，见 README） |
| `GRADIENT_CHECKPOINTING` | `1` | 1=省显存；24GB 卡可试 0 提速（约 15–25%），OOM 改回 1 |
| `MIN_SNR_GAMMA` / `USE_DEBIASED_LOSS` | `5` / `0` | Min-SNR gamma；设 `USE_DEBIASED_LOSS=1` 改用 `--debiased_estimation_loss`（二选一 A/B） |
| `TRAIN_TEXT_ENCODER` / `TEXT_ENCODER_LR` | `0` / `5e-5` | 1=不传 `--network_train_unet_only`，改训 TE（显存上涨；不能开 TE 缓存） |
| `MAX_TOKEN_LENGTH` | `225` | CLIP 字幕最大 token 数（防长字幕被默认 75 截断） |
| `FINAL_CKPT` | 空 | 导出哪一档（填 `05_lora_models` 里的文件名，如 `char_lora_v1-000008.safetensors`）；留空=最后一档（占位，建议按 06_eval 挑早档） |
| `EVAL_SIZE` / `EVAL_STEPS` / `EVAL_CFG` / `EVAL_SEEDS` | `832x1216` / `28` / `5.0` / `1001,1002` | 自动验收：原生 1MP 同态出图参数（Euler a / 28 步 / CFG 5） |
| `EVAL_MAX_CKPTS` | `6` | 最多挑几个 epoch 档出图（均匀抽，必含最后一档） |
| `EVAL_HIRES` / `HIRES_SCALE` / `HIRES_DENOISE` / `HIRES_STEPS` | `1` / `1.5` / `0.33` / `20` | Stage C Hires.fix 1.5× + denoise 0.33 |

验收提示词：`config/prompts.txt` 每行一条，`{trigger}` 自动替换成 `TRIGGER`。默认给了 5 条：3 条白底基础（半身/全身/特写）+ 2 条新场景/新服装（教室、夜街雨衣）用来测泛化（过拟合会把它们拉回训练图的背景/姿势/服装）。开了 `ENABLE_PROMPT_HELPER=1` 会生成 `config/prompts_auto.txt` 并优先使用。

---

## 4. 启动 / 开机自启 / 断点续跑

```bash
cd /root/autodl-tmp/illustrious-lora-pipeline
bash run_pipeline.sh          # 一键全自动：装环境→下模型→数据→训练→验收→导出
bash run_pipeline.sh status   # 看阶段进度（✓ / ·）
bash run_pipeline.sh reset    # 只清阶段标记（可重跑）；FORCE=1 等价于 reset 后跑
```

开机自启（三路自动适配，脚本自己判断环境）：

```bash
bash install_autostart.sh     # 装；末尾会打印立刻启动命令和 AutoDL 提示
bash uninstall_autostart.sh   # 卸
```

- **有 systemd 的机器**（你自己的服务器/云主机）：写 `/etc/systemd/system/lora-pipeline.service` 并 `enable`，真·开机自启（`After=network-online.target`）。
- **有 crontab 的机器**：加 `@reboot /bin/bash <ROOT>/run_boot.sh`。
- **AutoDL 普通容器（无 systemd、cron 不一定起）**：写 `/etc/profile.d/zz-lora-pipeline.sh` + `~/.bashrc` 钩子，**每次开机后第一次打开终端/登录时**后台拉起（`LORA_PIPELINE_BOOTED` 防重复，flock 防并行）。
- AutoDL 真·开机自启的三条路（`install_autostart.sh` 也会打印）：
  - A：实例开机后在 JupyterLab 终端执行一次 `nohup bash /root/autodl-tmp/illustrious-lora-pipeline/run_boot.sh >/dev/null 2>&1 &`
  - B：把实例类型改成「弹性部署」，启动命令填 `/bin/bash /root/autodl-tmp/illustrious-lora-pipeline/run_boot.sh`
  - C：无卡模式上传/改配置 → 切 GPU 模式 → 终端执行 A

运行中 `/etc/network_turbo` 存在时 install.sh 会自动 `source` 它（AutoDL 学术加速，下 HuggingFace/GitHub 更快）。

### 4.1 人工精挑（可选）

默认 `AUTO_MODE=1` 去重后全收。想手挑：`AUTO_MODE=0` 启动 → 流水线在 `dedupe` 后停下并打印提示 → 在 JupyterLab 里打开 `data/02_candidates/preview.html`（或下载到本地用浏览器打开）→ 勾选要保留的图 → 点「导出 manual_pick.txt」→ 把这个文件存到 `data/00_pick.txt` → 把 `AUTO_MODE` 改回 `1` → `bash run_pipeline.sh` 继续。

### 4.2 断点续跑 / 重跑某段

- 每个阶段成功写 `data/.state/<stage>.done`；重跑 `run_pipeline.sh` 自动跳过已完成阶段。
- 想只重跑某段：`rm data/.state/train_v1.done data/.state/train_v2.done` 再 `bash run_pipeline.sh`（同理 `split`/`dedupe`/`upscale`/`tag`/`build`/`export`）。
- 全量重来：`bash run_pipeline.sh reset`（素材、模型、已训练输出不删；数据集/候选/评估目录会在对应阶段清空重建）。
- 日志：`logs/pipeline.log`（总控+各阶段 stdout/stderr），自启时另有 `logs/boot.log`。

---

## 5. 各阶段细节（自动部分）

### 5.1 切镜 `split_panels.py`
白边投影递归切分：先按水平方向找「整行纯白/近白」的 gutters，再在每行内按垂直方向切并排的两格；切点要求两侧都有 ≥ `MIN_PANEL_SIDE_PX`(256) 的内容；单块/覆盖面积 85% 以上则不切原样拷贝。`00_official_color` 的图加前缀 `official__` 直通。产物 `data/01_panels/` + `_split_report.csv`。

### 5.2 去重 `dedupe_ccip.py`
输入 `01_panels` → 输出 `02_candidates`：
1) **dhash 去重**：与已保留图 64bit 汉明距离 ≤ `DEDUP_HAMMING`(5) → 剔除，原因 `dup_of:<file>`；
2) **头数**：`imgutils.detect.detect_heads` 检测数 > `MAX_HEADS`(1) → 剔除（库缺失/失败会自动跳过并记日志）；
3) **CCIP**：`data/00_ref` 有图且 `CCIP_ENABLE=1` 时，计算候选与参考图的 `ccip_difference`，> `CCIP_KEEP_MAX`(0.32) → 剔除，原因 `far_from_ref:<score>`；
4) 写 `_report.csv`（file,keep,reason,w,h,kind,sat_ratio,heads,ccip_to_ref）+ `preview.html`。

### 5.3 分流 + 超分 `upscale.py`
按 `is_color_image`（HSV S>40 像素占比 ≥ `COLOR_SAT_RATIO`）分成彩 → `03_selected_color`、黑白 → `03_selected_manga`（若 `00_pick.txt` 存在则只处理名单内文件）。短边 < `UPSCALE_MIN_SIDE`(1024) 用 spandrel 加载 `RealESRGAN_x4plus_anime_6B.pth` 推理（tile 512/overlap 32，fp16，CUDA），长边超 `UPSCALE_MAX_SIDE`(4096) 用 LANCZOS 缩回；模型缺失时原图照抄 + 警告。报告 `data/_upscale_report.csv`。

### 5.4 打标 `tag_wd14.py`
WD14 `SmilingWolf/wd-eva02-large-tagger-v3`（`model.onnx` + `selected_tags.csv`），预处理照官方 HF space app.py（RGBA 白底合成→RGB→补白方→BICUBIC 448→0–255 float32→BGR→加 batch 维），输出即概率。规则：只取 `category=0`（general）、概率 ≥ `TAG_THRESHOLD`(0.35)、按概率降序，最多保留 `TAG_MAX_COUNT`(50) 个（防 75 token 截断 + 降噪）；丢弃与触发词重名、丢弃 `monochrome/greyscale/grayscale/manga`（彩图集）；黑白目录自动追加 `EXTRA_TAGS_BW`；字幕首词=`TRIGGER`（后跟 `, `）。`pipeline.env` 的 `DROP_TAGS` 里的词会被剔除（发色/瞳色/发饰等永久特征可借此绑到触发词而非 tag）；写 `<同名>.txt` + `_tag_report.csv` + `_tag_freq.txt`，日志会提醒你扫 `_tag_freq.txt` 复核 WD14 错标。onnxruntime 优先 CUDA，失败回退 CPU。

### 5.5 组数据集 `build_dataset.py`
清空重建 `data/04_lora_dataset/{color,bw}`：彩图命名 `{TRIGGER}_c_001.ext`、黑白 `{TRIGGER}_b_001.ext`，字幕跟着复制（缺字幕只写触发词）。repeats 公式：`max(1, min(MAX_REPEATS, round(DATASET_EPOCH_IMAGES * share / n)))`，其中 share 是彩/黑白目标占比（0.63 / 0.37）——正是原图 otanashi v2 的算法：13 彩 ×12=156 + 48 黑白 ×2=96 → 252 图/epoch、彩 61.9%、126 步/epoch。写 `dataset.toml`（`enable_bucket=true, min_bucket_reso=512, max_bucket_reso=1536, bucket_reso_steps=64, bucket_no_upscale=false`；`[[datasets]] resolution="1024,1024" batch_size=2`；两个 subset：`shuffle_caption={SHUFFLE_CAPTION}`、`keep_tokens={KEEP_TOKENS}`、`caption_dropout_rate`（`CAPTION_DROPOUT`，默认 0.05）、`caption_tag_dropout_rate`（`TAG_DROPOUT`，默认 0 不写）、`caption_extension=".txt"`）+ `_dataset_summary.txt`。注意：TOML 模式下 repeats 只看 `num_repeats`，文件夹名写 `5_xxx` 无效。

### 5.6 训练 `train.sh`
见第 6 节参数对照。v1 存 `{TRIGGER_SAFE}_v1-*.safetensors`（每 2 epoch 一档 + 最后一档），v2 以 v1 最后一个权重 `--network_weights` 续训并存 `{TRIGGER_SAFE}_v2-*.safetensors`。

### 5.7 自动验收 `generate_eval.py`
- 自动挑 `05_lora_models/*.safetensors`（按 epoch 数字排序，最多 `EVAL_MAX_CKPTS` 个，均匀抽且必含最后一档；也可 `--ckpts` 手动指定）。
- 每个 ckpt 独立加载底模 + `load_lora_weights`，Euler a，`EVAL_SEEDS` 每个 seed：出 `p{i}_s{seed}_base.png`（Stage B 原生 1MP 同态）→ Hires.fix 1.5× denoise 0.33 20 步 → `p{i}_s{seed}_hires.png`（Stage C）；每个 ckpt 第一组 prompt×seed 另出 `p1_s{seed}_no_trigger.png` 和并排图 `p1_s{seed}_AB_trigger_left.png`（A/B 测试）。
- 产物：`data/06_eval/<ckpt名>/…`、`data/06_eval/compare_grid.png`（各 epoch 同 prompt 同 seed 横排）、`data/06_eval/report.html`（浏览器打开看全部）。
- 选档：看横排 + A/B（无触发词），挑**最早**通过新场景/新服装泛化的 1–3 个 epoch，不要默认最后一档；自动验收只在强度 1.0 出图，定档前请在 WebUI 补扫 0.6/0.8/1.0 强度（好 LoRA 0.7–1.0 就能用；>1.2 才见效=欠训，0.6 就崩=过训）。挑好后在 `pipeline.env` 设 `FINAL_CKPT=<文件名>` 重跑 export，或复制到 `final/` 替换成品名。

### 5.8 导出 `export_lora.py`
默认选当前 TRIGGER 的最新 v2（没有 v2 就选最新 v1）复制为 `data/05_lora_models/final/{TRIGGER_SAFE}_lora.safetensors`；设了 `FINAL_CKPT=<文件名>` 则导出指定档；未设时日志会警告“最后一档≠最好”。并写 `final/README.md`（模型卡：触发词、底模、超参、数据配比摘要、用法、验收对比图位置）和 `CHANGELOG.md`。换过 TRIGGER 时旧触发词的文件不会被导出。

---

## 6. 训练超参对照表（原图 vs pipeline.env）

| 项 | 原图 | 本流水线（变量） |
|---|---|---|
| 底模 | Illustrious-XL v2.0 | `BASE_MODEL_REPO/FILE` → `OnomaAIResearch/Illustrious-XL-v2.0` → `Illustrious-XL-v2.0.safetensors`（6.9GB，非 gated） |
| 分辨率 / 桶 | 1024×1024，512–2048 | `RESOLUTION=1024`、`MIN_BUCKET=512`、`MAX_BUCKET=1536`（按官方上限收紧）、`BUCKET_STEP=64` |
| 网络 | dim 32 / alpha 32，仅 UNet | `LORA_DIM=32`、`LORA_ALPHA=32`、默认 `--network_train_unet_only`；`TRAIN_TEXT_ENCODER=1` 时改训 TE |
| 优化器 | Prodigy lr=1.0 d_coef=0.8 | `--optimizer_type Prodigy --learning_rate 1.0 --optimizer_args decouple=True weight_decay=0.01 d_coef=0.8 use_bias_correction=True safeguard_warmup=True` |
| 调度 | constant，warmup 0 | `--lr_scheduler constant --lr_warmup_steps 0` |
| 稳定化 | min_snr 5.0 / noise_offset 0.03 | `MIN_SNR_GAMMA=5`（或 `USE_DEBIASED_LOSS=1` 改用 debiased loss 做 A/B）、`--noise_offset 0.03` |
| 精度/显存 | bf16、bs 2、sdpa、gradient_checkpointing | `--mixed_precision bf16`、`BATCH_SIZE=2`、`--sdpa`、`GRADIENT_CHECKPOINTING=1`、`--cache_latents_to_disk` |
| 文本条件 | keep_tokens=1, shuffle | `SHUFFLE_CAPTION=1`、`KEEP_TOKENS=1`、`CAPTION_DROPOUT=0.05`（因此**不能** `--cache_text_encoder_outputs`）；`MAX_TOKEN_LENGTH=225`、`TAG_MAX_COUNT=50` 防截断 |
| 轮数 | 14–16 epoch，每 2 epoch 存 | `TRAIN_EPOCHS=14`、`TRAIN_SAVE_EVERY=2` |
| v2 续训 | d_coef=0.6 到 e16 | `CONTINUE_EPOCHS=2`、`CONTINUE_D_COEF=0.6`、`--network_weights <v1最后>` |
| 保存格式 | safetensors | `--save_model_as safetensors --save_precision fp16` |
| 数据配比 | 彩 62–65% / 黑白 35–38%，252 图/epoch | `DATASET_EPOCH_IMAGES=252`、`DATASET_COLOR_RATIO=0.63`、`MAX_REPEATS=30` |
| 验收出图 | 832×1216、Euler a、28 步、CFG 5 | `EVAL_SIZE=832x1216 EVAL_STEPS=28 EVAL_CFG=5.0 EVAL_SEEDS=1001,1002` |
| Hires.fix | 1.5–1.75×，R-ESRGAN 4x+ Anime6B，18–20 步，denoise 0.32–0.35 | `HIRES_SCALE=1.5 HIRES_DENOISE=0.33 HIRES_STEPS=20` |
| 写词模型 | 「Kano Qwen3-8B」 | 可选 `Qwen/Qwen3-8B-GGUF` Q4_K_M + llama-server（`ENABLE_PROMPT_HELPER=1`）；默认不用，手写 `config/prompts.txt` |

---

## 7. 出图精修（人工，WebUI / ComfyUI）

自动验收已经帮你做完 Stage B（原生 1MP 同态基图）和 Stage C（Hires.fix），并给了 A/B 对照。剩下三步必须在 WebUI 里做：

1. **挂载**：Illustrious-XL v2.0 底模 + `data/05_lora_models/final/{TRIGGER_SAFE}_lora.safetensors`，提示词触发词 + 普通 danbooru tag；采样 Euler a / 28–30 步 / CFG 5；底图 832×1216。
2. **Hires.fix**（不想要 `generate_eval.py` 那 1.5× 的话）：放大 1.5–1.75×，放大算法 R-ESRGAN 4x+ Anime6B，步数 18–20，重绘幅度 0.32–0.35。
3. **Stage D · ADetailer 修脸**：ADetailer 扩展，模型 adetailer 默认检测器（yolov8n-face/yolov8x 等），`ad_prompt` **留空**（保留原提示词），ADetailer denoising strength ≤ 0.4（原图建议 max_r=0.15 指 inpaint「仅蒙版区域」时的重绘幅度上限口径，按你的 WebUI 版本对应设置），依次单独修：脸（1024 分辨率）→ 眼 → 嘴 → 手 → 头饰（1024）。**一次只修一个部位**，逐项出图对比。
4. **Stage E · 局部重绘兜底**（ADetailer 修不好的部位）：整图回传 Inpaint，蒙版预留 96–128 像素羽化，重绘幅度 0.60；发卡/发饰区域不好看时，用「填充蒙版内容 + 重绘幅度 0.75」把它抹掉重建。
5. **提示词策略**（原图给的两条路）：
   - **策略 A（保留轻量引导）**：括号权重如 `(side braid:1.2)`、`(black hairpin:1.25)`、`black hairpin / hair ornament / black flower`；**禁用** `hair ornament on right side` 这类方位短语。
   - **策略 B（彻底 0 标签绑定）**：发型特征词 0 条，全靠触发词 + 局部重绘补细节。
6. **显存铁律（16GB 卡）**：先写词（跑完 Qwen/llama-server 就关掉）→ 再开 WebUI 出图；两者不要同时开。流水线里 `prompt_helper.py` 用完会自己 `terminate` server。
7. 坑：只有 5 张 3 个特写视图时，别硬训独立饰品（发卡）LoRA——先把特写素材扩到 10–20 张多视角再训。

---

## 8. 成本估算（一次完整跑，AutoDL 按量）

| 项 | 说明 |
|---|---|
| 模型下载 | 底模 6.9GB + WD14 0.3GB + ESRGAN 18MB（+可选 Qwen 5GB）；用 AutoDL 学术加速/hf-mirror，约 5–20 分钟 |
| 数据步骤 | 切镜/去重/打标/超分/出图：几十张～几百张约 10–30 分钟（3090） |
| 训练 v1+v2 | 3090 ≈1.1–1.3 小时 / 4090 ≈0.85–1 小时 / 5090 ≈0.5 小时（2016 步，bs=2） |
| 自动验收 | 6 ckpt × 5 prompt × 2 seed 基图+Hires+A/B ≈ 15–30 分钟 |
| 合计 | AutoDL 3090 ≈ ¥4.6、4090 ≈ ¥6.4、5090 ≈ ¥8.9（固定 3h + 训练）；加试错重训 ≈ ¥20–40 封顶 |
| 省钱 | 无卡模式传数据/改配置（¥0.1/时）；跑完拷回成品再关机；不用一上来包周/包月 |

---

## 9. 排错

| 现象 | 处理 |
|---|---|
| `缺 sd-scripts` | 跑 `bash install.sh`（会 clone kohya-ss/sd-scripts 到 `vendor/sd-scripts`） |
| `缺底模/WD14` | 跑 `python scripts/fetch_assets.py`；网络差先 `source /etc/network_turbo` |
| fetch 下载 hf 超时 | 确认 `HF_ENDPOINT=https://hf-mirror.com`；重跑即可（已下好的文件按大小跳过，不会重下） |
| 训练 OOM | `config/pipeline.env` 改 `BATCH_SIZE=1`；确认没同时开 llama-server/WebUI；`CACHE_LATENTS=1` 保持开 |
| 触发词不灵/角色像但绑不住 | 先设 `SHUFFLE_CAPTION=0` 重跑 build+train 做 A/B；仍不灵设 `TRAIN_TEXT_ENCODER=1`（等价去掉 `--network_train_unet_only`、改用 `--text_encoder_lr 5e-5`；**不要**开 `--cache_text_encoder_outputs`，OOM 就 `BATCH_SIZE=1`） |
| 验收出黑图/NaN | SDXL VAE fp16 溢出：WebUI 加 `--no-half-vae`；脚本验收可把 `pipe.vae.to(torch.float32)`；训练保持 bf16 或加 `--no_half_vae` |
| 50 系镜像缺 torch 装成 cu124 | `install.sh` 已能检测 50 系自动改用 cu128 源；也可在 `pipeline.env` 设 `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128` 后重跑 |
| 报 AMD ROCm/HIP 或 `torch 不是 CUDA 版` | 本流水线只支持 NVIDIA CUDA（AMD/CPU/Apple 均不支持）→ 换 NVIDIA 卡 + CUDA 12 镜像；若是缺 torch 导致装了 CPU 版，删掉 torch 并设好 `TORCH_INDEX_URL` 重跑 `bash install.sh` |
| 报 `CC < 8.0`（V100/T4/20 系） | 不支持 bf16 硬件加速 → 换 Ampere 及以上（RTX 30/40/50 系或 A 系）；24G 档首选 3090/4090 |
| WD14 错标/漏标污染字幕 | 看 `_tag_freq.txt` 高频词，把污染 tag 写进 `DROP_TAGS`，`rm data/.state/tag.done data/.state/build.done` 后重跑 |
| `check_env` 报显存 <16GB | 换 24G 卡（3090/4090），或接受 bs=1 慢速跑 |
| 训练报 `cache_text_encoder_outputs` 与 shuffle 冲突 | 我们没开 TE 缓存；若你手动加了 `--cache_text_encoder_outputs`，去掉它（或关 shuffle_caption） |
| `detect_heads` 没跑成 | 缺 `dghs-imgutils`：`pip install -r requirements.txt`；缺它只是跳过头数过滤，不阻断 |
| 超分没生效 | 日志里「没找到模型 … RealESRGAN_x4plus_anime_6B.pth → 原图照抄」= fetch 没下到；重跑 `python scripts/fetch_assets.py --only esrgan` |
| `eval` 失败 | 不阻断成品；看 `logs/pipeline.log` 里 `[eval]` 行，手动重跑 `python scripts/generate_eval.py` |
| 开机没自动跑 | AutoDL 普通容器无 systemd：按 `install_autostart.sh` 打印的方式 A/B/C 触发；或手动 `nohup bash run_boot.sh &` |
| 想换触发词/素材重来 | 改 `TRIGGER`、替换 `data/00_*` 素材 → `bash run_pipeline.sh reset` → `bash run_pipeline.sh`（注意清掉 `data/00_raw` 里的 demo_* 文件） |

---

## 10. 与原流程图的差异 & 未自动化项（如实）

1. **写词模型**：原图「Kano Qwen3-8B」公开查无此模 → 提供官方 Qwen3-8B Q4_K_M 替身（默认关闭）；手写 `config/prompts.txt` 完全够用。
2. **桶上限**：原图 512–2048 → 按 Illustrious-XL v2.0 官方推荐收紧到 1536（2048 桶在 16GB 卡上也跑不动 SDXL LoRA）。
3. **未自动化的原图环节**：① 去重后的**人工精挑**（提供 `AUTO_MODE=0` + `preview.html` 半自动）；② **ADetailer** 若干部位精修；③ **局部重绘**；④ 挑最终 epoch 档（看 `compare_grid.png` 人眼定，自动验收只给图不给结论）。
4. **自动验收是近似而非等价**：用 diffusers 管线（EulerAncestral + SDXL img2img Hires），不是 WebUI 的 R-ESRGAN 4x+ Anime6B 放大潜空间 Hires——观感接近但不是逐像素一致；最终成图以 WebUI 精修为准。
5. **AutoDL 开机自启**：官方文档没有普通实例的开机自启钩子；脚本做了 systemd/crontab/profile.d 三路，AutoDL 上实际生效的是「首次登录终端后自动后台拉起」或「弹性部署启动命令」，文档第 4 节已写清。
6. **实跑状态**：数据步骤已本地冒烟（切镜 9/9、彩 4/黑白 5、dataset.toml 正常、导出模型卡正常），shell 过 `bash -n`、Python 过 `py_compile`；训练/验收/下载未在真实 GPU 上实跑过（本机无 ≥16GB 卡），第一次跑请盯日志。
7. **仍需人眼抽检的残余项**：自动流水线不做水印/糊图/崩手/姿势多样性检测，`AUTO_MODE=1` 也不会在打标后停下复核 WD14 错标；首跑建议 `AUTO_MODE=0` 手挑，并至少扫一眼 `data/03_selected_*/_tag_freq.txt` 与 `_tag_report.csv`。角色 LoRA 的 `shuffle_caption` 与仅 UNet（`--network_train_unet_only`）都是常见默认但有争议——触发词不灵时按第 9 节排错做 A/B。

---

## 11. 优化方案

见 [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md)：已内置默认改动（TAG_MAX_COUNT / CAPTION_DROPOUT / MAX_TOKEN_LENGTH=225）+ A/B 实验顺序（SHUFFLE_CAPTION=0 → TRAIN_TEXT_ENCODER=1 → USE_DEBIASED_LOSS=1）+ 24GB 提速/验收提速/省钱建议与来源。