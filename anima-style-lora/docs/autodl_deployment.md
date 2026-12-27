# AutoDL 适配部署清单（Anima 2B Tsukiyo LoRA）

依据 2026-12-28 通过 CDP 读取的 AutoDL 官方全部帮助文档（93 页）整理。适用项目：`anima-style-lora/`。

## 必须记住的硬约束

- `/root/autodl-fs`（文件存储）：同地区共享、实例释放后仍在、多副本可靠；但为网络盘，IO 一般、小文件慢、大文件约 100MB/s；20GB 内免费，超出 ¥0.01/GB/日，inode 上限 20 万。**只放代码包、加密数据包、加密模型包、输出备份，不在上面解压训练集或跑训练。**
- `/root/autodl-tmp`（本地数据盘）：默认 50GB 免费，快，但**无冗余、不承诺可靠性**；扩容按当日最高容量计费（约 ¥0.0066/GB/日，会员价，关机也计到缩容/释放）。**训练工作目录、模型、解压后的数据集、输出都放这里。**
- 系统盘 `/` 只有 30GB；把 `HF_HOME`、`TMPDIR` 也设到 `/root/autodl-tmp/cache`。
- 普通容器实例连续关机 **15 天**释放并清空所有数据，不可恢复；主机下架至少提前 7 天提示；重置/更换镜像只清系统盘，数据盘与文件存储保留。训练完请**关机**保留数据，不要点**释放**。
- 按量计费从开机算到关机、按秒计、最低 0.01 元；**GPU 空转也计费**。无卡模式不是免费：¥0.1/小时（0.5 核/2GB，同一主账号同时只能一个），且会释放 GPU，下次开机可能没卡。
- 3090 24GB 是官方“性价比首选”（按量参考约 ¥1.7/小时，以控制台实时价/会员价为准）。按量实例重启按新价计费。
- **合规红线**：AutoDL 服务协议 4.2.7 禁止散布淫秽、色情内容，4.3.1 禁止侵害知识产权，6.1/6.2 要求上传/处理的数据合法且有授权；5.3 规定平台认定违规可封禁、终止服务，预缴费用可作违约金、数据可被清空。LUKS 加密只防静态泄露，不等于合规；**AutoDL 上只运行你有权使用且平台合规的数据，Pixiv 补充 LUKS 镜像默认不进入本 AutoDL 流程**。已上传到文件存储的 LUKS 请自行评估删除。

## 标准目录

```text
AutoDL 文件存储（/root/autodl-fs，慢但可靠，20GB 免费）
  anima_train_bundle.tar.gz          # 最新代码包（由 scripts/make_cloud_bundle.sh 重建后上传）
  tsukiyo_dataset_encrypted.7z       # 435 张加密数据集（约 1.28GB），训练前解密到本地盘
  tsukiyo_outputs/                   # 从本地盘同步回来的 outputs 备份
  # 其他不用的临时包请清理，保持总量 <20GB

本地数据盘（/root/autodl-tmp，50GB，无冗余）
  tsukiyo_run/                       # 项目工作根目录
  cache/huggingface/                 # HF_HOME
  cache/tmp/                         # TMPDIR
```

## 开卡前（本地 Windows / WSL）

- [ ] 重打最新代码包（旧 `anima_train_bundle.tar.gz` 是修复前脚本，不能再用）：
  ```bash
  # WSL / bash，进入 anima-style-lora/
  bash scripts/make_cloud_bundle.sh upload_staging/anima_train_bundle.tar.gz
  ```
  该包只含 `scripts/ configs/ docs/ data/training/dataset.toml README.md FROM_SCRATCH.md .gitignore`，不含数据/模型/输出/密码/state。
- [ ] 上传并覆盖 AutoDL 文件存储根目录的 `anima_train_bundle.tar.gz`；确认网页上传成功。
- [ ] 确认文件存储总占用 <20GB（当前主占用：数据集 7z 1.28GB + LUKS 128MB + 代码包 <1MB，远低于额度）；不要用 probe 文件测试上传。
- [ ] 确认加密数据集 `tsukiyo_dataset_encrypted.7z` 已在文件存储；密码只从本机输入，不写进仓库/命令历史/云文档。
- [ ] 到 AutoDL 控制台选：按量计费，**3090 24GB ×1**，镜像 **PyTorch 2.5.1 / Python 3.12 / CUDA 12.4**；数据盘保持默认 50GB 免费容量（不要付费扩容）。
- [ ] 合规：本次只跑 435 张主数据集；不要把 Pixiv 补充 LUKS 解开或并入 AutoDL 数据集。

## 实例内操作（建议在 JupyterLab 终端或 `screen`/`tmux` 中）

- [ ] 新建/进入本地盘工作目录（不要在 `/root/autodl-fs` 或 `/root` 下跑训练）：
  ```bash
  mkdir -p /root/autodl-tmp/tsukiyo_run /root/autodl-tmp/cache
  cd /root/autodl-tmp/tsukiyo_run
  ```
- [ ] 解压最新代码包：
  ```bash
  tar -xzf /root/autodl-fs/anima_train_bundle.tar.gz -C /root/autodl-tmp/tsukiyo_run
  ```
- [ ] 把 `tsukiyo_dataset_encrypted.7z` 从文件存储解密解压到本地盘，确认项目根出现：
  - `data/01_dataset/`（435 张 `tsukiyo_*` 图 + 同名 `.txt`）
  - `data/training/dataset.toml`
  - 明文只留在 `/root/autodl-tmp/tsukiyo_run/`，**不要解回 `/root/autodl-fs`**。
- [ ] 跑一键初始化（会自动执行：本地盘/磁盘空间检查 → PyTorch≥2.5 检查 → dataset-only 预检 → 固定 commit 的 sd-scripts 安装 → 下载三件套官方模型并校验 SHA256 → 全量预检失败即停）：
  ```bash
  cd /root/autodl-tmp/tsukiyo_run
  bash scripts/cloud_bootstrap.sh
  ```
  - 默认从 `hf-mirror.com` 下载 3 个必需模型（约 5.6GB），**默认跳过** WAI-ANIMA1（4.2GB，仅对照用；需要时 `INCLUDE_WAI=1 bash scripts/cloud_bootstrap.sh`）。
  - `HF_HOME`/`TMPDIR` 自动改到 `/root/autodl-tmp/cache/...`，不会塞满 30GB 系统盘。
  - sd-scripts 默认固定 `SD_SCRIPTS_COMMIT=88ff6b5391e89822d0463df8769591273d0d28b1`；拉取失败才回退 main 并警告。
  - 任一步失败直接退出；不要在预检失败时继续开训练烧卡。
- [ ] 人工确认 GPU 已就绪（可省，但第一次建议看）：
  ```bash
  nvidia-smi
  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
  ```

## 先 1 epoch 试跑（不要直接上 10 epoch）

- [ ] 开 `screen` 或 `tmux`，再跑 1 epoch 冒烟；日志实时看 `outputs/samples/pipeline.log`：
  ```bash
  screen -S tsukiyo
  cd /root/autodl-tmp/tsukiyo_run
  EPOCHS=1 bash scripts/autodl_run_epoch_comparison.sh
  ```
  该命令会：生成 epoch00 基线 8 张 → 训练 epoch 1 → 生成权重扫描 48 张 → 拼图/完整性检测 → 每完成一个 epoch 将 `outputs/` 同步到 `/root/autodl-fs/tsukiyo_outputs/`。
- [ ] 另开终端看进度、`nvidia-smi -l 1` 看 GPU 利用率；记录实际 `s/it`、单张出图耗时、显存峰值，估算跑满 10 epoch 的总费用。
- [ ] OOM 时在命令前加 `BLOCKS_TO_SWAP=4` 重试（会变慢）；不要盲目加卡/扩容。
- [ ] 若 1 epoch 失败：看 `outputs/samples/pipeline.log`；即使失败，wrapper 也会尝试把已有输出同步回文件存储后退出，随后手动关机（`/usr/bin/shutdown`）。

## 确认可跑后再上 10 epoch（或从 epoch 1 续跑）

- [ ] 同一条命令把 `EPOCHS=10`（已完成的 epoch 1 会自动跳过，从 state 续跑 epoch 2…）：
  ```bash
  cd /root/autodl-tmp/tsukiyo_run
  EPOCHS=10 bash scripts/autodl_run_epoch_comparison.sh
  ```
- [ ] 想跑完自动关机（推荐，防止忘记关机空转）；失败时也自动关机则另加 `AUTO_SHUTDOWN_ON_ERROR=1`：
  ```bash
  EPOCHS=10 AUTO_SHUTDOWN=1 bash scripts/autodl_run_epoch_comparison.sh
  ```
  - 自动关机命令是 `/usr/bin/shutdown`；只在输出同步/流程结束后执行；JupyterLab 里启动也能运行。
  - Ctrl-C/SIGTERM/SIGHUP 会按失败处理（rc=130/143/129），不会误触发 `AUTO_SHUTDOWN=1`；若同时开了 `AUTO_SHUTDOWN_ON_ERROR=1`，会先同步已有输出再关机。
  - 默认不建议一开始就开 `AUTO_SHUTDOWN_ON_ERROR=1`，先看一次报错再决定。
- [ ] 同步目的地可用 `AUTODL_SYNC_DEST=/root/autodl-fs/你的目录` 改；关闭同步用 `AUTODL_SYNC_AFTER_EPOCH=0`（不推荐在 AutoDL 上关闭，本地盘无冗余）。
- [ ] 收尾：确认 `/root/autodl-fs/tsukiyo_outputs/` 有 `tsukiyo_style_lora/`、`samples/`（含 `cartesian_report.json` 与拼图）等；在控制台点“关机”（不要“释放”），确认实例已关机停止计费；15 天内如需继续可开机（GPU 不预留，可能需等待/迁移）。

## 关键环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `EPOCHS` | `10` | 冒烟用 `1`；完整用 `10`；续跑保持 `10` 自动跳过已完成 epoch |
| `AUTODL_SYNC_AFTER_EPOCH` | `1`（wrapper 内） | 每个 epoch 及结束时同步到文件存储；核心 `run_epoch_comparison.sh` 默认 0 |
| `AUTODL_SYNC_DEST` | `/root/autodl-fs/tsukiyo_outputs` | 输出备份目录 |
| `AUTODL_MIN_FREE_GB` | `8`（训练 wrapper）/ `12`（bootstrap） | 本地盘最低剩余空间，低于则拒绝启动 |
| `AUTO_SHUTDOWN` | `0` | `1` = 全部成功后 `/usr/bin/shutdown` |
| `AUTO_SHUTDOWN_ON_ERROR` | `0` | `1` = 失败时也开机自动关机（需谨慎） |
| `INCLUDE_WAI` | `0` | `1` = 额外下载 4.2GB WAI-ANIMA1（对照用） |
| `SKIP_MODEL_HASH` | `0` | `1` = bootstrap 跳过 SHA256（不建议） |
| `AUTODL_ALLOW_NON_LOCAL` | `0` | 仅本地测试用；AutoDL 上会强制项目在 `/root/autodl-tmp/` |

## 明确不走的流程

- 不在 `/root/autodl-fs` 直接解压/训练/出图；
- 不把明文数据集、LUKS 明文、密码上传到文件存储；
- 不在 AutoDL 上解锁/并入 Pixiv 补充 LUKS（平台条款风险，仅本地/自控环境使用）；
- 不把 `anima_train_bundle.tar.gz` 当数据包（它只有代码/配置/文档）；数据集仍用加密 7z 单独上传/解密；
- 不点“释放”代替“关机”（释放后所有数据不可恢复）。