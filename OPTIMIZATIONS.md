# 优化方案（2026-12-27 调研版）

对象：本仓库的单角色 Illustrious-XL v2.0 LoRA（252 图/epoch、14+2 epoch、Prodigy、bs=2、16–24GB 卡、AutoDL）。
排序原则：**先零成本的数据/标注，再低风险默认值，再一次只改一项的 A/B，最后才是花钱/提速**。

## 0. 本次已直接落地的默认改动

| 改动 | 位置 | 为什么 |
|---|---|---|
| `TAG_MAX_COUNT=50`（每图最多 50 个 WD14 tag，按概率降序截断） | `scripts/tag_wd14.py` / `config/pipeline.env` | 降噪 + 防字幕超过 75 token 被默认 `max_token_length=75` 静默截断 |
| `--max_token_length 225` | `scripts/train.sh` | SDXL CLIP 支持分块编码到 225 token；长 tag 列表不再丢后半段 |
| `CAPTION_DROPOUT=0.05`（`caption_dropout_rate` 写进 dataset.toml） | `scripts/build_dataset.py` | 随机丢整条字幕，逼模型把触发词和角色特征绑得更紧（社区推荐 0.05–0.1） |
| `TAG_DROPOUT=0.0`（可调 0.05） | 同上 | 随机丢单个 tag；可选增强触发词绑定，但会略削弱 tag 控制力 |
| `USE_DEBIASED_LOSS=0` | `scripts/train.sh` | 设 1 时用 `--debiased_estimation_loss` 替换 `--min_snr_gamma`（两者二选一，做 A/B） |
| `TRAIN_TEXT_ENCODER=0` / `TEXT_ENCODER_LR=5e-5` | `scripts/train.sh` | 设 1 时不加 `--network_train_unet_only`、改用 `--text_encoder_lr 5e-5`（仍不开 TE 缓存） |
| `GRADIENT_CHECKPOINTING=1` | `scripts/train.sh` | 24GB 卡确认显存够时可设 0 提速（OOM 改回 1） |
| `MIN_SNR_GAMMA=5`、`MAX_TOKEN_LENGTH=225` | `scripts/train.sh` | 变成显式配置，方便 A/B |

上一轮已加：`DROP_TAGS`、`SHUFFLE_CAPTION`、`KEEP_TOKENS`、`FINAL_CKPT`、2 条新场景验收 prompt、TRIGGER 校验、CCIP 空目录告警。

## 1. P0：零成本、最值钱

1. **数据/标注**（收益大于所有超参）：特写占 40–50%、服装/背景/姿势多样、去掉水印/糊图/崩手；用 `DROP_TAGS` 把发色/瞳色/发饰等永久特征从字幕拿掉，让它们绑到触发词。
2. **人工复核**：首跑 `AUTO_MODE=0` 手挑；扫 `data/03_selected_*/_tag_freq.txt` 与 `_tag_report.csv`（WD14 经典错标：detached sleeves、twintails/two side up、兽耳头饰）。
3. **验收**：自动验收只在强度 1.0 出图；定档前在 WebUI 补扫 0.6/0.8/1.0，并优先选**最早**通过新场景/新服装 prompt 的档，不默认最后一档。

## 2. P2：A/B 实验清单（一次只改一项，同样 seed、同样数据）

| 顺序 | 改动 | 触发条件 | 预期 / 风险 |
|---|---|---|---|
| 1 | `SHUFFLE_CAPTION=0` | “像，但触发词不灵 / 特征不稳” | 角色 LoRA 有社区明确反对开 shuffle（说精度会掉），先 A/B |
| 2 | `TRAIN_TEXT_ENCODER=1`（lr 5e-5） | 关 shuffle 后仍绑不牢 | 有 Illustrious 实测不训 TE 触发词绑不住；显存上涨，OOM 时 `BATCH_SIZE=1`；**不能**开 `--cache_text_encoder_outputs` |
| 3 | `USE_DEBIASED_LOSS=1` | 细节/色彩学得慢 | 社区实测拟合与色彩更好；肢体崩坏率可能略升；和 `min_snr_gamma` 二选一 |
| 4 | `TAG_DROPOUT=0.05` 或 `CAPTION_DROPOUT=0.1` | 触发词仍偏弱 | 增强触发词绑定；tag 控制力略降 |
| 5 | `MIN_SNR_GAMMA=8` | 细节不足 | 论文推荐 5；8 需自测 |
| 6 | `LORA_DIM=16` / `64`、`BATCH_SIZE=4` | 明确欠拟合/过拟合或 24GB 有余量 | 一次只动一个；dim 改动要同步看 alpha 比例 |

## 3. P3：提速 & 省钱（仅 NVIDIA CUDA 方案；AMD/ROCm 不支持）

- 已开的最大加速项：`--cache_latents_to_disk`、`bf16`、`--sdpa`、`--persistent_data_loader_workers`、`max_data_loader_n_workers=2`。不要开 `--cache_text_encoder_outputs`（和 `shuffle_caption`/TE 训练冲突）。
- **24GB 卡**：可试 `GRADIENT_CHECKPOINTING=0`（gradient checkpointing 省显存但通常慢约 20%；显存够就关），或 `BATCH_SIZE=4`；OOM 就回退。
- **验收提速**：迭代期用 `EVAL_MAX_CKPTS=4`、`EVAL_SEEDS=1001`、`EVAL_HIRES=0`；终验再恢复 6×2×Hires。
- **不建议折腾**：`torch.compile`（30–60 分钟的训练，编译/换 ckpt 重编译的开销未必回本，sd-scripts 版本支持未验证）；xformers（`--sdpa` 已吃满）；`--clip_skip=2` 在 SDXL 训练里被忽略并告警（SDXL 默认用倒数第二层，Illustrious 推理侧 clip skip 2 即该默认行为）。
- **省钱**：传数据/改配置用 AutoDL 无卡模式 ¥0.1/h；训练 **3090 24G ¥1.32/h（首选）**、4090 24G ¥1.88/h（快约 20–30%）、5090 32G ¥2.78/h 需 torch≥2.7+cu128（install.sh 自动切源）；16G 卡（A4000 ¥0.92/h）是底线但易 OOM；AMD 卡不要租。拷回成品立刻关机。全流程约 ¥4–6，加试错 ¥20–40 封顶（见 `WORKFLOW.md` 第 8 节）。

## 4. 参考来源

- 参数/VRAM/VRAM 削減（としあき Wiki）：https://wikiwiki.jp/sd_toshiaki/%E5%AD%A6%E7%BF%92%E3%81%AB%E3%81%BE%E3%81%A4%E3%82%8F%E3%82%8B%E5%90%84%E3%83%91%E3%83%A9%E3%83%A1%E3%83%BC%E3%82%BF 、 https://wikiwiki.jp/sd_toshiaki/%E6%B6%88%E8%B2%BBVRAM%E3%81%AE%E5%89%8A%E6%B8%9B%EF%BC%8Fsd-scripts
- debiased estimation loss 实测：https://wikiwiki.jp/sd_toshiaki/%E5%AD%A6%E7%BF%92%E3%81%AB%E3%81%BE%E3%81%A4%E3%82%8F%E3%82%8B%E5%90%84%E3%83%91%E3%83%A9%E3%83%A1%E3%83%BC%E3%82%BF 、 https://licyk.github.io/2025/02/10/debiased_estimation_loss_in_stable_diffusion_model_training/
- 提速设置：https://techotakulab.com/lora-training-speedup-settings-2026/
- gradient checkpointing 慢约 20% / 省显存：https://www.shturl.cc/a275f01071ddddfdffd833a01c534443
- Illustrious 需训 TE、SDXL 忽略 `--clip_skip=2`：https://lilting.ch/articles/runpod-lora-cpu-gpu-split-dollar 、 https://zenn.dev/ojisan_ai_lab/articles/post-20260411-ltes8r
- caption_dropout 0.05–0.1 / keep_tokens / max_token_length 225：https://loradataset.com/blog/lora-captioning-guide-trigger-words
- min-SNR gamma 小数据集效果有限：https://hf.co/blog/sdxl_lora_advanced_script
- torch.compile 与 SDXL 推理加速（仅作背景，不建议本流水线引入）：https://pytorch.org/blog/accelerating-generative-ai-3/
- sd-scripts 多分辨率/字幕配置文档：http://raw.githubusercontent.com/kohya-ss/sd-scripts/main/docs/config_README-en.md