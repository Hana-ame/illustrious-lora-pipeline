# tsukiyo_v2 Clean Pipeline (`v2-clean-pipeline`, `hf-mirror` 版)

全量本地 `/root/autodl-tmp/tsukiyo_v2/` 隔离 + **`hf-mirror.com` 直接拉取数据集与底模** + 两阶段全显存常驻 + 独立单职责脚本 + 每 epoch 留档，不魔改上游 `kohya-ss/sd-scripts`。

## 目录结构

```text
anima-style-lora/
├── configs/
│   ├── train.env                      # 唯一配置源（HF_ENDPOINT=https://hf-mirror.com、数据集仓库、Rank64 alpha=32）
│   ├── eval_prompts.txt               # 16 条 Anima-Base v1.0 规范提示词（含 tsukiyo_style，seed 2101–2116）
│   └── eval_baseline_prompts.txt      # 16 条无触发词基线提示词（seed 2101–2116）
├── data/
│   └── training/dataset.toml          # 01_dataset（由 01 从 hf-mirror 拉取，不离线缩放原图）
└── scripts/
    ├── _common.sh                     # 公共日志与全局 GPU flock 锁
    ├── _train_rank_common.sh          # 训练常驻公共实现
    ├── _eval_resident_common.sh       # 评测常驻公共实现
    ├── _eval_5seed_common.sh          # 5-seed 动态展开评测公共实现（复用单份 16 条提示词）
    ├── build_anima_cache.py           # 独立 Latent + Qwen3 TE 磁盘 .npz 缓存器
    ├── resident_eval.py               # 单进程全显存常驻评测器（低秩热切 LoRA + 同 prompt 零补零合批）
    ├── build_grids.py                 # 增量/全量对比拼图生成器
    ├── 01_stage_to_tmp.sh             # 从 hf-mirror 拉取数据集与缺失底模（优先复用 /root/models 或 /root/autodl-fs）
    ├── 02_preflight_check.sh          # 零软链 + realpath + 图片与字幕强校验
    ├── 03_build_cache.sh              # 一次性构建 Latent + TE 磁盘 .npz 缓存
    ├── 04_train_rank32.sh             # Rank 32 (alpha=32) 单进程 10 epoch 常驻训练
    ├── 04_train_rank64.sh             # Rank 64 (alpha=32) 单进程 10 epoch 常驻训练
    ├── 05_eval_resident_rank32.sh     # Rank 32 常驻评测（496 张图零冷启：16 baseline + 10×3×16）
    ├── 05_eval_resident_rank64.sh     # Rank 64 常驻评测（496 张图零冷启：16 baseline + 10×3×16）
    ├── 06_build_grids.sh              # 增量（--epoch N）或全量生成 11 张对比拼图
    ├── 07_eval_5seed_rank32.sh        # Rank 32 独立 5-seed 评测（16×5×2 = 160 张，动态展开）
    ├── 07_eval_5seed_rank64.sh        # Rank 64 独立 5-seed 评测（16×5×2 = 160 张，动态展开）
    └── 08_archive_to_remote.sh        # 显式归档到 HF / 本地盘 /root/autodl-tmp/tsukiyo_v2_archive 并校验大小（支持 --skip-hf）
```

## 标准运行顺序（全程免交互，一条命令跑完关机）

在 `screen` / `tmux` 中直接运行：

```bash
cd /root/autodl-tmp/tsukiyo_v2/anima-style-lora

( set -euo pipefail; bash scripts/01_stage_to_tmp.sh && bash scripts/04_train_rank64.sh && bash scripts/05_eval_resident_rank64.sh && bash scripts/06_build_grids.sh 64 && bash scripts/07_eval_5seed_rank64.sh 10 1.0 && bash scripts/08_archive_to_remote.sh 64 --skip-hf ) 2>&1 | tee /root/autodl-tmp/tsukiyo_v2/run_r64_a32.log; /usr/bin/shutdown
```

> 如数据集仓库名或图片数量与默认（`Hana-ame/anima-tsukiyo-lora-dataset`，435 张）不同，或为私有仓库，在命令前传入环境变量即可：
> `HF_DATASET_REPO=<你的仓库> EXPECTED_TOTAL_COUNT=<张数> HF_TOKEN=<可选>`

## 关键参数说明

- **数据与底模拉取**：`01_stage_to_tmp.sh` 默认通过 `HF_ENDPOINT=https://hf-mirror.com` 拉取 `HF_DATASET_REPO`；3 个底模优先复用 `/root/models` 或 `/root/autodl-fs`，缺失时同样走 `hf-mirror.com` 从 `circlestone-labs/Anima` 下载。
- **归档位置**：`08_archive_to_remote.sh` 将 LoRA（仅 `.safetensors`）/ samples / grids / eval_5seed / configs 归档到本地数据盘 `/root/autodl-tmp/tsukiyo_v2_archive/rank_<n>` 并校验字节大小；不写入 `/root/autodl-fs`。
- **Rank / Alpha**：`configs/train.env` 默认 `RANK64_ALPHA=32`、`RANK32_ALPHA=32`（均支持环境变量覆写）。
- **评测出图量**：单 rank `05` 共 496 张（16 baseline + 10 epoch × 3 weight × 16 prompt）；`06` 生成 11 张拼图；`07` 仅对最终选定 epoch/weight 生成 160 张（80 base + 80 LoRA）。
- **评测 LoRA 显存常驻**：esident_eval.py 在评测开始前一次性把全部待用 epoch 的 LoRA 低秩因子预加载进 GPU 显存（r64 每份约 175MB，10 份约 1.75GB），merge 模式同时把命中层的干净原始权重备份常驻 GPU（按 r64 280 层估算约 3.36GB）；切换 epoch/权重系数不再逐 epoch 读盘、逐层 .to(cuda) 或 CPU↔GPU 搬运。当前 05 观察占用约 6.7GB，新增约 5.1GB，24GB 显存预计余量充足。
