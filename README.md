# AutoDL 工作流 V4 (`v4-autodl-workflow`)

专为 AutoDL 单卡环境（24GB / 32GB）打造的极简 Anima LoRA 训练与评测工作流。

```bash
# 1. 编辑 configs/workflow.conf（只需按文件内 e.g. 示例改 PROJECT / TRIGGER / DATASET 共 3 行）
vim configs/workflow.conf

# 2. 搬运底模与数据集到 /root/autodl-tmp/（自动识别目录 / 压缩包 / 直链 URL / hf:user/repo）
bash scripts/01_stage_to_tmp.sh

# 3. 一键开跑（默认归档校验完成后自动关机；加 --fast-eval 快验，加 --no-shutdown 不关机）
bash scripts/run_all.sh --fast-eval
```

完整说明见 `MANUAL.md`。
