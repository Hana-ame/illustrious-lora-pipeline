# AutoDL 适配部署清单（Anima 2B Tsukiyo LoRA）

依据 2026-12-28 通过 CDP 读取的 AutoDL 官方全部帮助文档（93 页）整理。适用项目：`anima-style-lora/`。

## 必须记住的硬约束

- `/root/autodl-fs`（文件存储）：同地区共享、实例释放后仍在、多副本可靠；但为网络盘，IO 一般、小文件慢、大文件约 100MB/s；20GB 内免费，超出 ¥0.01/GB/日，inode 上限 20 万。**只放模型/加密数据包/输出备份；不放代码包（代码直接 GitHub clone）；不在上面解压训练集或跑训练。**
- `/root/autodl-tmp`（本地数据盘）：默认 50GB 免费，快，但**无冗余、不承诺可靠性**；扩容按当日最高容量计费（约 ¥0.0066/GB/日，会员价，关机也计到缩容/释放）。**工作目录、git 仓库、模型、解压后的数据集、输出都放这里。**
- 系统盘 `/` 只有 30GB；`HF_HOME`、`TMPDIR` 也设到 `/root/autodl-tmp/cache`。
- 普通容器实例连续关机 **15 天**释放并清空所有数据，不可恢复；主机下架至少提前 7 天提示；重置/更换镜像只清系统盘，数据盘与文件存储保留。训练完请**关机**保留数据，不要点**释放**。
- 按量计费从开机算到关机、按秒计、最低 0.01 元；**GPU 空转也计费**。无卡模式不是免费：¥0.1/小时（0.5 核/2GB，同一主账号同时只能一个），且会释放 GPU，下次开机可能没卡。
- 3090 24GB 是官方“性价比首选”（按量参考约 ¥1.7/小时，以控制台实时价/会员价为准）。按量实例重启按新价计费。
- **合规红线**：AutoDL 服务协议 4.2.7 禁止散布淫秽、色情内容，4.3.1 禁止侵害知识产权，6.1/6.2 要求上传/处理的数据合法且有授权；5.3 规定平台认定违规可封禁、终止服务，预缴费用可作违约金、数据可被清空。LUKS 加密只防静态泄露，不等于合规；**AutoDL 上只运行你有权使用且平台合规的数据，Pixiv 补充 LUKS 镜像默认不进入本 AutoDL 流程**。已上传到文件存储的 LUKS 请自行评估删除。

## 目录布局

```text
AutoDL 文件存储（/root/autodl-fs，慢但可靠，20GB 免费）
  anima-base-v1.0.safetensors       # 4.18GB 训练底模（已上传）
  qwen_3_06b_base.safetensors       # 1.19GB 文本编码器（已上传）
  qwen_image_vae.safetensors        # 253MB VAE（已上传）
  tsukiyo_dataset_encrypted.7z      # 435 张加密数据集（约 1.28GB），训练前解密到本地盘
  tsukiyo_pixiv_supplement_luks.img # 历史文件，本 AutoDL 流程不使用
  SHA256SUMS.txt                    # 上述模型的校验清单
  tsukiyo_outputs/                  # 从本地盘同步回来的样本/拼图/report 备份（LoRA 上传 HF，*.safetensors 与 *-state 默认不写入）
  # 不在这里放任何代码包/临时包；总量保持 <20GB（同步前默认 19GB 硬预算拦截）

本地数据盘（/root/autodl-tmp，50GB，无冗余）
  tsukiyo_run/                      # git clone 的仓库根目录（含 anima-style-lora/）
  tsukiyo_run/anima-style-lora/outputs/rank_sweep/rank_<n>/lora/  # LoRA 与 state（本地保留，LoRA 生成即上传 HF）
  cache/huggingface/                # HF_HOME
  cache/tmp/                        # TMPDIR

HuggingFace 私有仓库 Hana-ame/anima-tsukiyo-lora
  rank_<n>/<filename>.safetensors   # 每个 epoch 编号 checkpoint + 最终无编号模型（约 7.1GB 总量）
```

代码不再走文件存储：AutoDL 上直接 `git clone` GitHub 仓库（`https://github.com/Hana-ame/illustrious-lora-pipeline.git`）即可，GitHub 克隆足够快。

## 开卡前（本地 Windows / WSL）

- [ ] 确认文件存储里有：核心三模型 + `tsukiyo_dataset_encrypted.7z` + `SHA256SUMS.txt`；总占用 <20GB（用控制台文件存储页核对；不要用 probe 文件测上传协议）。
- [ ] 确认没有旧代码包（`anima_*.tar.gz` 已删除）；代码通过 GitHub 获取。
- [ ] 数据集密码只从本机输入，不写进仓库/命令历史/云文档；本机密码文件为 `data/.state/encrypted_archive_password.txt`。
- [ ] 到 AutoDL 控制台选：按量计费，**vGPU-32GB 或 3090 24GB ×1**，镜像 **PyTorch 2.5.1 / Python 3.12 / CUDA 12.4**；数据盘保持默认 50GB 免费容量（不要付费扩容）。
- [ ] 合规：本次只跑 435 张主数据集；不要把 Pixiv 补充 LUKS 解开或并入 AutoDL 数据集。

## 实例内：clone + 单个脚本开跑（推荐）

在实例终端（JupyterLab 终端或 `screen`/`tmux`）里先按官方《学术资源加速》文档开启代理，再 clone，然后只跑一个脚本：

```bash
source /etc/network_turbo
git clone --depth 1 https://github.com/Hana-ame/illustrious-lora-pipeline.git /root/autodl-tmp/tsukiyo_run
bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
```

> 官方文档要求访问 GitHub/HuggingFace 前 `source /etc/network_turbo`，使用完建议 `unset http_proxy && unset https_proxy` 避免影响正常网络。脚本内部也会处理：`autodl_oneclick.sh` 在 clone/update 仓库前自动加载 `/etc/network_turbo` 并在之后 unset；`setup_sd_scripts.sh` 在拉取 sd-scripts 的 GitHub fetch/clone 前自动加载、clone 完成后在 pip 安装前 unset；`upload_lora_to_hf.sh` 在执行 HF 预检/上传前若检测到 `/etc/network_turbo` 会自动 source（仅影响该上传子进程；本地/非 AutoDL 无此文件则跳过）。`AUTODL_USE_TURBO=0` 可关闭这些行为。

`autodl_oneclick.sh` 按顺序完成：

1. 确认在 `/root/autodl-tmp` 本地盘；定位仓库（若从仓库外运行会自行 clone 到 `/root/autodl-tmp/tsukiyo_run`，clone 前自动 source `/etc/network_turbo`）。
2. 若 `data/01_dataset` 不足 435 图 + 435 字幕：从 `/root/autodl-fs/tsukiyo_dataset_encrypted.7z` 解密解压到本地盘项目目录（交互式隐藏输入密码；也支持 `DATASET_7Z_PASSWORD_FILE` / `DATASET_7Z_PASSWORD`）；若缺 `7z` 自动 `apt-get install p7zip-full`。已存在时跳过，不会重复解压。
3. 调 `scripts/cloud_bootstrap.sh`：本地盘/空间检查 → PyTorch≥2.5/CUDA → dataset-only 预检 → 固定 commit sd-scripts 与依赖 → **优先从 `/root/autodl-fs` 复制核心三模型到本地盘并校验大小+SHA256，缺失或损坏再回退 `hf-mirror.com` 下载** → 全量预检失败即停。
4. 默认 `RANKS="32 64 128"` 顺序跑 rank sweep，每个 rank `EPOCHS=10` 完整 epoch 00–10：该 rank 的 `epoch_00_baseline` 8 张生成后立即同步样本；每轮训练完成后**先把该轮编号 LoRA checkpoint 上传 HuggingFace 并校验远端 size**，再生成 48 张权重扫描图、立即拼出 `epoch_XX_weight_sweep.jpg` 并只把样本/拼图同步回 `/root/autodl-fs/tsukiyo_outputs/`（`HF_UPLOAD_LORA=1` 默认 `AUTODL_SYNC_LORAS=0`，`*.safetensors` LoRA 与 state 都不进文件存储，默认 19GB 预算保护 20GB 上限），再进下一轮；全部结束检查该 rank 488 格并生成跨 epoch 拼图，再进入下一个 rank。`RANKS=32 EPOCHS=1` 可只冒烟一个 rank 的第一个 epoch。

完整 32→64→128 并逐轮留档（默认就是 3 rank × 10 epoch；`AUTO_SHUTDOWN=1` 全部成功后自动关机）。运行前先在终端提供 HF token（不写进仓库/命令历史）：

```bash
read -rsp 'HF token: ' HF_TOKEN; echo; export HF_TOKEN
# 可选：export HF_TOKEN_FILE=/root/autodl-tmp/hf_token（chmod 600）
RANKS="32 64 128" EPOCHS=10 AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
```

如需先验证 1 epoch（显式冒烟，只跑 rank 32 的 epoch 00 + epoch 01 图）：

```bash
RANKS=32 EPOCHS=1 bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
```

只想先跑 32（之后再 `RANKS="64 128"` 续跑）：

```bash
RANKS=32 EPOCHS=10 AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
```

> 默认 rank/alpha = 32/32、64/64、128/128，LR=2e-5（`configs/train.env`），保存精度 bf16。冒烟阶段不建议加 `AUTO_SHUTDOWN_ON_ERROR=1`（失败时保留现场方便排查）；确认稳定后再按需加。完整跑时即使失败/中断，wrapper 也会同步已完成的 epoch 输出。脚本内的模型/数据初始化都可重复执行且会跳过已完成项。

## 分步等价命令（排查时用）

```bash
cd /root/autodl-tmp/tsukiyo_run/anima-style-lora
# 仅解数据 + 装环境/模型/预检，不开训练：
AUTODL_SKIP_TRAIN=1 bash scripts/autodl_oneclick.sh
# 只跑训练 wrapper（默认 RANKS="32 64 128"、EPOCHS=10；冒烟用 RANKS=32 EPOCHS=1）：
bash scripts/autodl_run_epoch_comparison.sh
```

`cloud_bootstrap.sh` 单独运行时默认跳过可选 `WAI-ANIMA1`（4.2GB，仅对照用）；需要时 `INCLUDE_WAI=1 bash scripts/cloud_bootstrap.sh`（文件存储没有该文件时会从 hf-mirror 下载）。

## 完整 0–10 画图留档（默认可一键跑完）

- [ ] 开 `screen` 或 `tmux`，先 `read -rsp 'HF token: ' HF_TOKEN; echo; export HF_TOKEN`，再直接跑默认 3 个 rank × 10 epoch（每 rank 488 张：epoch_00 基线 8 张 + 每轮 48 张，逐轮生成/上传 LoRA/拼图/同步样本；日志实时看 `outputs/rank_sweep/rank_<n>/samples/pipeline.log`）：
  ```bash
  screen -S tsukiyo
  bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
  ```
- [ ] （可选）先加 `RANKS=32 EPOCHS=1` 只跑 1 epoch 冒烟，记录实际 `s/it`、单张出图耗时、显存峰值，估算总费用；冒烟后再跑默认会跳过已完成 epoch 并从 state 续跑。
- [ ] 另开终端看 `nvidia-smi -l 1` 与 `tail -f outputs/rank_sweep/rank_32/samples/pipeline.log`；OOM 时在命令前加 `BLOCKS_TO_SWAP=4` 重试（会变慢）；不要盲目加卡/扩容。
- [ ] 若中途失败：看对应 rank 的 `pipeline.log`；即使失败，wrapper 也会尝试把已有输出同步回文件存储后退出，随后手动关机（`/usr/bin/shutdown`）。

## 完整跑完自动关机（推荐）

- [ ] 默认已是 `RANKS="32 64 128"`、`EPOCHS=10`；`AUTO_SHUTDOWN=1` 全部 rank 成功后自动关机：
  ```bash
  RANKS="32 64 128" EPOCHS=10 AUTO_SHUTDOWN=1 bash /root/autodl-tmp/tsukiyo_run/anima-style-lora/scripts/autodl_oneclick.sh
  ```
  - 自动关机命令是 `/usr/bin/shutdown`；只在输出同步/流程结束后执行；JupyterLab 里启动也能运行。
  - Ctrl-C/SIGTERM/SIGHUP 按失败处理（rc=130/143/129），不会误触发 `AUTO_SHUTDOWN=1`；若同时开了 `AUTO_SHUTDOWN_ON_ERROR=1`，会先同步已有输出再关机。
  - 默认不建议一开始就开 `AUTO_SHUTDOWN_ON_ERROR=1`，先看一次报错再决定。
- [ ] 同步目的地可用 `AUTODL_SYNC_DEST=/root/autodl-fs/你的目录` 改；关闭同步用 `AUTODL_SYNC_AFTER_EPOCH=0`（不推荐在 AutoDL 上关闭，本地盘无冗余）。
- [ ] 收尾：确认 `/root/autodl-fs/tsukiyo_outputs/` 有 `rank_sweep/rank_<n>/samples/`（含 `cartesian_report.json` 与拼图）且**没有 `*.safetensors` LoRA / `*-state`**；HF 私有仓库 `Hana-ame/anima-tsukiyo-lora` 的 `rank_<n>/` 下有每个编号 checkpoint 与最终无编号模型（3 rank × 11 个 = 33 个）；本地盘保留 `outputs/rank_sweep/rank_<n>/lora/` 的 LoRA + state（确认 HF 可下载后如需释放本地盘可手动删除已上传 LoRA 副本）。确认整个文件存储 <20GB（约 9.4–10.6GB：模型/数据约 7GB + 样本 2.4–3.6GB，LoRA 不占文件存储）；在控制台点“关机”（不要“释放”），确认实例已关机停止计费；15 天内如需继续可开机（GPU 不预留，可能需等待/迁移）。

## 关键环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `RANKS` | `32 64 128` | rank sweep 顺序；每 rank `alpha=rank`、LR 2e-5、独立 `outputs/rank_sweep/rank_<n>/`；`RANKS=32` 单跑，`RANKS="64 128"` 续跑后续 rank |
| `EPOCHS` | `10`（oneclick/wrapper/rank sweep 默认） | 每个 rank 跑 epoch 00–10，逐轮生成 48 张样本 + `epoch_XX_weight_sweep.jpg` 并同步归档；`RANKS=32 EPOCHS=1` 用于可选冒烟；续跑保持 10 自动跳过已完成 epoch |
| `HF_UPLOAD_LORA` | `1` | 每个 LoRA checkpoint 生成后立即上传 HuggingFace；启动前 `upload_lora_to_hf.sh --check` 预检 token/仓库，失败 exit 13；`0` 关闭并回退为把 LoRA 同步文件存储（需自担 20GB 配额） |
| `HF_LORA_REPO` | `Hana-ame/anima-tsukiyo-lora` | HF 私有模型仓库；remote 路径 `rank_<n>/<filename>` |
| `HF_LORA_REPO_TYPE` / `HF_LORA_PRIVATE` | `model` / `1` | 仓库类型与创建私有标志 |
| `HF_TOKEN` / `HF_TOKEN_FILE` | 无 | 运行期 HF token（也自动查 `HF_HOME/token`、`~/.cache/huggingface/token`、`~/.huggingface/token`）；不写入仓库/日志 |
| `AUTODL_SYNC_LORAS` | `0`（HF 上传开启时；关闭上传时 `1`） | 是否把 `*.safetensors` LoRA 镜像到 `/root/autodl-fs`；默认 0，LoRA 只留本地盘 + HF，不占 20GB 文件存储 |
| `AUTODL_SYNC_STATES` | `0` | 默认不同步 `*-state*`（只留本地盘续跑）；设为 `1` 才会镜像 state（注意 20GB 配额） |
| `AUTODL_FS_BUDGET_GB` | `19` | `/root/autodl-fs` 全盘配额保护：同步前估算预计占用，超过即 exit 12 拒绝复制；设 `0` 关闭（不推荐） |
| `AUTODL_USE_TURBO` | `1` | 在 GitHub clone/update、sd-scripts fetch/clone 前 source `/etc/network_turbo`，完成后 unset 代理；`0` 关闭 |
| `DATASET_7Z_PASSWORD` / `DATASET_7Z_PASSWORD_FILE` | 空（交互式隐藏输入） | 数据集 7z 密码；不要写进仓库/云端/日志 |
| `AUTODL_DATASET_ARCHIVE` | `/root/autodl-fs/tsukiyo_dataset_encrypted.7z` | 数据集加密包路径 |
| `AUTODL_MODEL_SOURCE_DIR` | `/root/autodl-fs` | bootstrap 先从该目录复制同名模型到本地盘并校验 |
| `AUTODL_REPO_DIR` | `/root/autodl-tmp/tsukiyo_run` | 仓库克隆/运行目录（须在本地盘） |
| `AUTODL_UPDATE_REPO` | `0` | `1` = 启动前 `git pull --ff-only` 更新代码 |
| `AUTODL_SKIP_TRAIN` | `0` | `1` = 只做数据解密 + bootstrap，不进入训练 |
| `AUTODL_SYNC_AFTER_EPOCH` | `1`（wrapper 内） | 每个 epoch 的样本+拼图生成后及结束时只同步样本/report 到文件存储（`*.safetensors` 与 `*-state` 默认排除；全盘超过 19GB 预算则拒绝）；核心 `run_epoch_comparison.sh` 默认 0 |
| `AUTODL_SYNC_DEST` | `/root/autodl-fs/tsukiyo_outputs` | 样本备份目标目录 |
| `AUTODL_MIN_FREE_GB` | `8`（训练 wrapper）/ `12`（bootstrap） | 本地盘最低剩余空间，低于则拒绝启动 |
| `AUTO_SHUTDOWN` | `0` | `1` = 全部成功后 `/usr/bin/shutdown` |
| `AUTO_SHUTDOWN_ON_ERROR` | `0` | `1` = 失败时也自动关机（需谨慎） |
| `INCLUDE_WAI` | `0` | `1` = 额外准备 4.2GB WAI-ANIMA1（对照用） |
| `SKIP_MODEL_HASH` | `0` | `1` = bootstrap 跳过 SHA256（不建议） |
| `AUTODL_ALLOW_NON_LOCAL` | `0` | 仅本地/WSL 测试用；AutoDL 上会强制项目在 `/root/autodl-tmp/` |

## 明确不走的流程

- 不再把代码打包上传到文件存储，也不在实例里解压 `anima_train_bundle.tar.gz`：代码一律 GitHub clone；
- 不在 `/root/autodl-fs` 直接解压/训练/出图；
- 不把明文数据集、LUKS 明文、密码上传到文件存储；
- 不在 AutoDL 上解锁/并入 Pixiv 补充 LUKS（平台条款风险，仅本地/自控环境使用）；
- 不点“释放”代替“关机”（释放后所有数据不可恢复）。