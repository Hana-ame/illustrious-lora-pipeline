# AutoDL 工作流 V4 操作手册

专为 **AutoDL 单卡（24GB / 32GB）** 设计的零负担 Anima LoRA 训练工作流：
- **只需编辑 1 个配置文件的 3 行**：项目名、触发词、数据源（自动识别目录 / 压缩包 / 直链 URL / Hugging Face）。
- **全盘锁在 `/root/autodl-tmp/`**：除第 1 步搬运和最后一步归档外，全部缓存、训练、评测与 ComfyUI 临时文件均不碰系统盘与远程盘，零软链。
- **24G ComfyUI 实时共存**：点出图 `< 2ms` 秒停训练，**出图结束 0 秒立即恢复**。
- **默认跑完自动关机**：归档校验通过后 30 秒倒计时自动关机（加 `--no-shutdown` 取消）。

## 一、3 步上手

### 1. 解压并编辑 `configs/workflow.conf`（只需改前 3 行，文件内自带 `e.g.` 示例）
```bash
unzip -q autodl_workflow_v4.zip -d /root/autodl-tmp
cd /root/autodl-tmp/autodl-workflow
vim configs/workflow.conf
```
按文件内注释与 `e.g.` 示例填好 `PROJECT`、`TRIGGER`、`DATASET` 即可：
- **目录**：`DATASET="/root/autodl-fs/my_dataset"`
- **压缩包**：`DATASET="/root/autodl-fs/my_dataset.7z"`（支持 `.7z` / `.zip` / `.tar.gz` / `.tar.xz`）
- **直链 URL**：`DATASET="https://example.com/my_dataset.zip"`
- **Hugging Face**：`DATASET="hf:username/my_dataset"`（仅拉子目录写 `hf:username/my_dataset/subdir`；私有库先 `export HF_TOKEN="hf_xxx"`）

### 2. 搬运底模与数据集到 `-tmp`
```bash
bash scripts/01_stage_to_tmp.sh
```

### 3. 一键开跑（默认跑完自动关机）
```bash
# 快速验收（训练 + 4 分钟快验 + 归档 + 自动关机）
bash scripts/run_all.sh --fast-eval

# 完整评测（训练 + 全量评测 + 拼图 + 归档 + 自动关机）
bash scripts/run_all.sh

# 跑完不关机
bash scripts/run_all.sh --fast-eval --no-shutdown
```

## 二、24GB 边训边用 ComfyUI（秒停 / 0 秒恢复）
1. 终端 1 启动带守护器的全流程（或单独训练 `bash scripts/04_train_comfy.sh`）：
   ```bash
   bash scripts/run_all.sh --with-comfy --fast-eval
   ```
2. 终端 2 启动 24G 共存版 ComfyUI：
   ```bash
   bash scripts/start_comfyui_24g.sh
   ```
在 ComfyUI 点 **Queue Prompt** 时训练瞬间暂停，出图完成且队列清零后 **0 秒自动恢复**。

## 三、常用排障
- **30 秒关机倒计时想取消**：直接按 `Ctrl+C`。
- **想自定义评测提示词**：改 `configs/eval_prompts.txt` 或 `configs/eval_prompts_fast.txt` 后重跑一次 `01_stage_to_tmp.sh`。
- **24G 共存 ComfyUI 显存吃紧**：启动时临时提高预留显存 `COMFY_RESERVE_VRAM=12 bash scripts/start_comfyui_24g.sh`。
