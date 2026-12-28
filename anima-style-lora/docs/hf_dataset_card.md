---
license: other
language:
  - zh
  - en
tags:
  - anime
  - text-to-image
  - lora
  - training-dataset
  - anima
  - tsukiyo
---

# Anima 2B — Tsukiyo 画师风格 LoRA 数据集

用于训练 **Anima 2B**（`circlestone-labs/Anima`）画师风格 LoRA 的图文数据集，触发词 `tsukiyo_style`。

## 内容

- **图集**：435 张原图（[Artist] Tsukiyo 画集，e-hentai gid `3079737`），逐张通过图片页 `Download original` 入口下载；无该入口的页面回退到页面主图 `#img`（`xres=org` 原图）。
- **规范化图片**：`data/01_dataset/tsukiyo_001.<ext> … tsukiyo_435.<ext>`（保留原格式；最短边 403px，最长边 6608px；无重复/跳过）。
- **字幕**：每张图片同名 `.txt`（如 `tsukiyo_001.txt`），格式为 `tsukiyo_style, <general tags...>`；使用 WD14 EVA02-Large v3 自动打标，阈值 0.35，最多 40 个 general 标签，去除角色/分级标签。
- **训练配置**：`data/training/dataset.toml`（sd-scripts 格式：1024 分辨率、bucket 512–1536 step 64、batch 1、num_repeats 1、caption_dropout_rate 0.05、shuffle_caption=false）。
- **统计与报告**：`data/01_dataset/_dataset_stats.json`、`_tag_report.csv`、`_tag_freq.txt`。

## 目录结构

```
data/
├── 01_dataset/
│   ├── tsukiyo_001.png
│   ├── tsukiyo_001.txt
│   ├── ...
│   ├── _dataset_stats.json
│   ├── _tag_report.csv
│   └── _tag_freq.txt
└── training/
    └── dataset.toml
```

## 用途与限制

- 仅用于个人学习、研究目的的画师风格 LoRA 训练；原图版权归原作者所有，请勿再分发原图或训练产物。
- 公开托管于 HuggingFace datasets（`Hana-ame/anima-tsukiyo-lora-dataset`）；云 GPU 机器可直接下载。
- 训练脚本与流程见 GitHub 仓库 `Hana-ame/illustrious-lora-pipeline`（`scripts/prepare_dataset.py`、`scripts/tag_wd14.py`、`scripts/train_anima_lora.sh`、`scripts/cloud_bootstrap.sh`）。

## 数据来源

- e-hentai gallery: `https://e-hentai.org/g/3079737/f615f34ce7/`（[Artist] Tsukiyo）
- 下载脚本：`scripts/download_ehentai_originals.mjs`（逐页 `Download original`，回退 `#img`）
- 模型：Anima Base v1.0 `https://huggingface.co/circlestone-labs/Anima`