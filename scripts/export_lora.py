#!/usr/bin/env python3
"""STEP 5b：导出成品 + 模型卡

把 05_lora_models 里最新的 v2（没有就最新 v1）复制到 05_lora_models/final/，
写 README.md（模型卡：触发词/底模/超参/数据配比/怎么用）和 CHANGELOG.md。
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

from common import D, ENV, log


def main() -> int:
    src = D("05_lora_models")
    files = sorted([p for p in src.glob("*.safetensors") if p.is_file()], key=lambda p: (p.stat().st_mtime, p.name))
    if not files:
        log("export", "05_lora_models 里没有 .safetensors → 训练还没产出")
        return 1

    trigger = ENV.get("TRIGGER", "char_lora")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in trigger)
    v2 = [p for p in files if "_v2" in p.name]
    pick = (v2 or files)[-1]

    final = src / "final"
    final.mkdir(parents=True, exist_ok=True)
    dst = final / f"{safe}_lora.safetensors"
    shutil.copy2(pick, dst)

    summary = ""
    sp = D("04_lora_dataset", "_dataset_summary.txt")
    if sp.is_file():
        summary = sp.read_text(encoding="utf-8").strip()

    card = f"""# {trigger} · Illustrious-XL v2.0 角色 LoRA

- 成品文件：`{dst.name}`（源：`{pick.name}`）
- 触发词：`{trigger}`（权重生效的只有第一个词，dataset.toml 里 keep_tokens=1 锁死）
- 底模：Illustrious-XL v2.0（OnomaAIResearch/Illustrious-XL-v2.0，SDXL 系）
- 规格：LoRA dim={ENV.get('LORA_DIM')} / alpha={ENV.get('LORA_ALPHA')}，仅 UNet（network_train_unet_only）
- 训练：sd-scripts sdxl_train_network.py，Prodigy(lr=1.0, d_coef={ENV.get('D_COEF')}) → 续训 d_coef={ENV.get('CONTINUE_D_COEF')}，
  min_snr_gamma=5，noise_offset=0.03，bf16，bs={ENV.get('BATCH_SIZE')}，SDPA，gradient_checkpointing，
  分桶 1024×1024，桶范围 {ENV.get('MIN_BUCKET')}–{ENV.get('MAX_BUCKET')}（Illustrious v2.0 官方上限 1536），
  shuffle_caption + keep_tokens=1，v1 {ENV.get('TRAIN_EPOCHS')} epoch + v2 续训 {ENV.get('CONTINUE_EPOCHS')} epoch

## 数据配比
```
{summary}
```

## 怎么用
- WebUI：底模选 Illustrious-XL v2.0 → LoRA 页（或提示词里写 `<lora:{safe}_lora:0.8>`）→ 触发词 `{trigger}` + 普通 danbooru tag；
  采样 Euler a / 28–30 步 / CFG 5；底图 832×1216（1MP 同态）；Hires.fix 1.5–1.75× + R-ESRGAN 4x+ Anime6B + denoise 0.32–0.35。
- 自动验收对比图：`data/06_eval/compare_grid.png` + `data/06_eval/report.html`（A/B 无触发词对照也在这里）。
- 选哪档：看 06_eval 里同一 prompt 同 seed 的横排对比，挑最像的 1–3 个 epoch；把对应文件复制到 final 替换即可。

生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}
"""
    (final / "README.md").write_text(card, encoding="utf-8")
    with open(final / "CHANGELOG.md", "a", encoding="utf-8") as fp:
        fp.write(f"- {time.strftime('%Y-%m-%d %H:%M')}  export {pick.name} → {dst.name}\n")
    log("export", f"成品 → {dst}")
    log("export", f"模型卡 → {final / 'README.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())