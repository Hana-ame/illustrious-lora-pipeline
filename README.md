# illustrious-lora-pipeline

GitHub: https://github.com/Hana-ame/illustrious-lora-pipeline

## 仓库内容

- **本目录**：Illustrious-XL v2.0 角色 LoRA 自动流水线（`WORKFLOW.md`、`OPTIMIZATIONS.md`、`run_pipeline.sh`）。
- **`anima-style-lora/`**：Anima 2B Tsukiyo 画风 LoRA 项目，见 [anima-style-lora/README.md](anima-style-lora/README.md)、人读版执行计划 [anima-style-lora/PLAN.md](anima-style-lora/PLAN.md) 和从零 TODO 清单 [anima-style-lora/FROM_SCRATCH.md](anima-style-lora/FROM_SCRATCH.md)。

把《AI DRAW WORKFLOW BLUEPRINT · 角色 LoRA 炼成全流程指南》（kfmax tid=1088615 第 9 图；Illustrious-XL v2.0 + sd-scripts + Prodigy）做成一条**放素材就自动跑、可开机自启、断了能续跑**的流水线。

- 运行环境：Linux + **NVIDIA GPU（仅 CUDA，不支持 AMD/ROCm、CPU、Apple）**，≥16GB 显存、Ampere 及以上（30/40/50 系或 A 系；V100/T4/20 系不支持 bf16，install.sh/check_env 会直接拒绝）；推荐 AutoDL 的 **3090 24G（¥1.32/h，性价比首选）/ 4090 24G（¥1.88/h，快一点）**，5090 32G 需 cu128（¥2.78/h）；A4000 16G 是底线但易 OOM
- 全流程：等素材 → 装环境/下模型 → 切镜 → 去重(哈希+头数+CCIP) → 彩/黑白分流+超分 → WD14 反推标签 → 组数据集(彩 63% / 黑白 + repeats + 分桶 512–1536) → v1 14 epoch → v2 续训 2 epoch(d_coef 0.6) → 自动验收出图(Hires.fix + A/B) → 导出成品 + 模型卡
- **完整操作手册见 [WORKFLOW.md](WORKFLOW.md)**；**优化方案见 [OPTIMIZATIONS.md](OPTIMIZATIONS.md)**；本文件是工程说明。

## 30 秒上手（AutoDL 等租用实例）

```bash
# 0) 把整个文件夹放到数据盘（重启不丢）：/root/autodl-tmp/illustrious-lora-pipeline
# 1) 放素材（每张漫画页/reference 一张图，文件名随意）：
#      data/00_raw/            漫画页（会被自动切开）
#      data/00_official_color/ 官方彩图/立绘（原样直通）
#      data/00_ref/            （可选）同一角色的清晰参考图，用来做 CCIP 过滤
# 2) 改配置（触发词必改）：config/pipeline.env  →  TRIGGER=你的触发词
# 3) 一键跑（自动装环境+下 9GB 模型+数据+训练+验收+导出；断了重跑会从断点继续）：
cd /root/autodl-tmp/illustrious-lora-pipeline
bash run_pipeline.sh
# 想让它开机/登录自动跑：
bash install_autostart.sh
```

没有 GPU 时可以先用假数据在本地验证数据步骤：

```bash
python scripts/make_demo_data.py && python scripts/split_panels.py && python scripts/dedupe_ccip.py \
  && python scripts/upscale.py   # 无模型时会原图照抄并警告，属正常
```

## 目录结构

```
config/pipeline.env      全局配置（触发词、阈值、训练超参、验收参数…都在这）
config/prompts.txt       验收提示词（{trigger} 占位）
config/prompts_auto.txt  （可选）Qwen 自动生成的验收提示词，有则优先用
scripts/
  common.py              公共：读 env、路径、日志、dhash、彩图判定
  split_panels.py        ① 漫画页切镜（白边投影递归切分；官方彩图直通）
  make_preview.py        给候选图生成 preview.html（手挑用）
  dedupe_ccip.py         ② dhash 去重 + 头数>MAX_HEADS 剔除 + CCIP 离群剔除
  upscale.py             ③ 彩/黑白分流 + RealESRGAN x4plus_anime_6B 超分（spandrel 加载）
  tag_wd14.py            ④ WD14 EVA02-large 反推 danbooru 标签 → 字幕 .txt
  build_dataset.py       ⑤ 组 data/04_lora_dataset/{color,bw} + repeats + dataset.toml
  fetch_assets.py        下载底模 / WD14 / RealESRGAN（可选 Qwen3-8B GGUF + llama.cpp）
  check_env.py           环境自检（显存/依赖/资产）
  train.sh               STEP 4 训练（v1 主线 14 epoch / v2 续训 2 epoch）
  generate_eval.py       STEP 5 自动验收出图（基图 + Hires.fix + A/B + compare_grid + report.html）
  prompt_helper.py       （可选）Qwen3-8B 自动写验收提示词
  export_lora.py         导出成品 + 模型卡 README.md + CHANGELOG.md
  make_demo_data.py      造 2 页假漫画 + 1 张官方图用于本地冒烟
install.sh               一次性装环境（torch 检查 / sd-scripts / 依赖 / onnxruntime-gpu）
run_pipeline.sh          总控（阶段状态机 + flock 防并发；status / reset 子命令）
run_boot.sh              开机入口（等 5s → run_pipeline.sh，日志 logs/boot.log）
install_autostart.sh     装开机自启（systemd → crontab → profile.d/.bashrc 三级自动适配）
uninstall_autostart.sh   卸开机自启
requirements.txt         额外 Python 依赖
data/                    素材与全部中间/输出（00_raw … 06_eval，见 WORKFLOW.md）
data/.state/*.done       阶段完成标记（删掉某个 .done 或跑 reset 即重跑对应阶段）
models/                 底模、wd14、esrgan、qwen 模型
vendor/sd-scripts/       kohya-ss/sd-scripts（install.sh clone）
vendor/llama.cpp/        （可选）llama-server 二进制
logs/                    pipeline.log / boot.log
```

## 阶段状态机（run_pipeline.sh）

`bash run_pipeline.sh status` 查看：`install → assets → split → dedupe → （人工精挑 gate）→ upscale → tag → build → train_v1 → train_v2 → prompt_helper(可选) → eval → export`

- 每个阶段成功后写 `data/.state/<stage>.done`，重跑自动跳过 → **断线/关机后重跑即续跑**。
- `bash run_pipeline.sh reset` 只清进度标记（保留素材/模型/已生成文件）；`FORCE=1 bash run_pipeline.sh` 等价于 reset 再跑。
- 同一时间只允许一个实例（`flock logs/.pipeline.lock`），开机自启与手动重跑不冲突。
- 出错即停（install/assets/dataset/train/export）；eval 失败不阻断成品。
- `AUTO_MODE=0` 时在 `dedupe` 之后停下等你手挑：打开 `data/02_candidates/preview.html` 勾选保留图 → 导出 `manual_pick.txt` 存到 `data/00_pick.txt` → 改回 `AUTO_MODE=1` 重跑。

## 补齐/修正的缺项（与原流程图对照）

| 原流程图 | 本流水线 | 为什么 |
|---|---|---|
| 「Kano Qwen3-8B」写提示词 | 可选 `prompt_helper.py` 用官方 `Qwen/Qwen3-8B-GGUF` Q4_K_M + llama.cpp llama-server | 公开渠道查无「Kano Qwen3-8B」；且默认不开（ENABLE_PROMPT_HELPER=0），用 `config/prompts.txt` 手写即可；开着时也是写完词就杀进程释放显存 |
| 分辨率桶 512–2048 | 512–1536 | Illustrious-XL v2.0 官方推荐桶上限 1536，2048 会爆显存/画崩 |
| 去重：只提「哈希/头数/CCIP」思路 | `dedupe_ccip.py` 全实现：8×8 dhash、imgutils detect_heads、CCIP（需 00_ref） | 原图没有代码 |
| 超分「R-ESRGAN 4x+ Anime6B」 | spandrel 直接加载 HF 镜像权重 `RealESRGAN_x4plus_anime_6B.pth` | 不依赖 basicsr（basicsr 在新 torch 上装不上） |
| 示例数据 otanashi 13 彩×12 + 48 黑白×2 = 252/epoch、彩 61.9% | `build_dataset.py` 按同一公式自动算 repeats（`DATASET_EPOCH_IMAGES=252`、`DATASET_COLOR_RATIO=0.63`、`MAX_REPEATS=30`） | 原图没给算法 |
| ADetailer 修脸/眼/嘴/手/头饰、局部重绘兜底 | **不自动化**——自动验收只做 Stage B/C/A-B；D/E 需要 WebUI/ComfyUI 手工（步骤见 WORKFLOW.md 第 6 节） | 需要人看脸、框选区 |
| 「开机就能跑」 | `install_autostart.sh` 三路自启 + `run_pipeline.sh` 等待素材轮询 + 断点续跑 | 原图没提 |

## 注意事项 / 已知边界

- **未在真实 GPU 上实跑过**：本机 GTX 750 Ti 2GB 跑不了；数据步骤（切镜/去重/超分分流/建数据集/导出）已在本地 Windows 用 demo 数据冒烟通过（9 张 panel、彩 4 / 黑白 5、dataset.toml 正常），shell 脚本过 `bash -n`，Python 过 `py_compile`；训练/验收/下载脚本按 sd-scripts main 与 diffusers 0.40 的源码/文档写，第一次真跑请盯 `logs/pipeline.log`。
- 训练默认 `--sdpa`、`bf16`、`gradient_checkpointing`、`--network_train_unet_only`、`--cache_latents_to_disk`，**不**开 `--cache_text_encoder_outputs`（sd-scripts 明确：用 shuffle_caption 时不能缓存 TE 输出）。
- 50 系（Blackwell）需要 torch ≥ 2.7 + cu128 镜像；缺 torch 时 install.sh 按 `pipeline.env` 的 `TORCH_INDEX_URL` 装（默认 cu124，50 系改成 `https://download.pytorch.org/whl/cu128`）。
- AutoDL 普通实例没有 systemd：重启后不会自动执行开机脚本——用 `install_autostart.sh` 打印的三种触发方式（JupyterLab 终端 `nohup bash run_boot.sh &` / 弹性部署启动命令 / 无卡模式改配置再切卡）。
- 16GB 显存铁律：验收出图时不要同时开 llama-server（脚本里已保证用完即杀）；训练 bs=2 若 OOM 把 `BATCH_SIZE` 改 1。
- **坑清单审计（2026-12-27）新增旋钮**：`DROP_TAGS`（剔掉 WD14 标错的永久特征 tag）、`SHUFFLE_CAPTION`/`KEEP_TOKENS`（角色 LoRA 可 A/B 关 shuffle）、`FINAL_CKPT`（按 06_eval 指定导出档；默认最后一档只是占位）、`TORCH_INDEX_URL`；`config/prompts.txt` 增 2 条新场景/新服装泛化 prompt；`TRIGGER` 含空格/逗号会在 tag/build 直接报错。
- **仍需人眼抽检**：自动流程不检测水印/糊图/姿势多样性，`AUTO_MODE=1` 不会在打标后停下复核 WD14 错标；首跑建议 `AUTO_MODE=0` 手挑，并看 `data/03_selected_*/_tag_freq.txt` / `_tag_report.csv`；自动验收只跑强度 1.0，定档前按 WORKFLOW 5.7 补扫 0.6/0.8/1.0。
- **优化方案（2026-12-27）**：详见 [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md)。已默认 `TAG_MAX_COUNT=50`、`CAPTION_DROPOUT=0.05`、`--max_token_length 225`；新增 `USE_DEBIASED_LOSS`、`TRAIN_TEXT_ENCODER`/`TEXT_ENCODER_LR`、`GRADIENT_CHECKPOINTING`、`MIN_SNR_GAMMA` 等 A/B 开关（一次只改一项）。