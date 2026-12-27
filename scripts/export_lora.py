#!/usr/bin/env python3
"""STEP 5b：导出成品 + 模型卡

默认把当前 TRIGGER 的最后一档（优先 v2）复制到 05_lora_models/final/；
可在 pipeline.env 设 FINAL_CKPT=<文件名> 指定要导出的 epoch 档（推荐：按 06_eval 挑最早通过新场景测试的那档，别默认最后一档）。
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
    trigger = ENV.get("TRIGGER", "char_lora")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in trigger)
    all_files = sorted([p for p in src.glob("*.safetensors") if p.is_file()], key=lambda p: (p.stat().st_mtime, p.name))
    if not all_files:
        log("export", "05_lora_models 里没有 .safetensors → 训练还没产出")
        return 1
    # 只认当前触发词前缀，避免换过 TRIGGER 后把旧触发词的文件当成成品
    files = [p for p in all_files if p.name.startswith(f"{safe}_")]
    if not files:
        log("export", f"05_lora_models 里没有 {safe}_*.safetensors（只有 {[p.name for p in all_files]}）")
        return 1

    want = ENV.get("FINAL_CKPT", "").strip()
    if want:
        hits = [p for p in files if p.name == want or p.stem == want]
        if not hits:
            log("export", f"✗ FINAL_CKPT={want!r} 不在 {[p.name for p in files]} 里")
            return 1
        pick = hits[0]
    else:
        v2 = [p for p in files if "_v2" in p.name]
        pick = (v2 or files)[-1]
        log("export", "⚠ 未设 FINAL_CKPT：默认导出最后一档（最晚 epoch，容易过拟合，不一定是最好）；"
                      "请按 data/06_eval 选档后设 FINAL_CKPT=<文件名> 重跑，或手动复制替换 final/")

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
- 触发词：`{trigger}`（dataset.toml 里 keep_tokens={ENV.get('KEEP_TOKENS', '1')} 只锁字幕最前面 N 个 token；触发词尽量用单个词）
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
- 选哪档：看 06_eval 里同一 prompt 同 seed 的横排对比（含无触发词 A/B），挑最早通过“新场景/新服装”泛化测试的 1–3 个 epoch；自动导出的可能只是最后一档占位，请在 WebUI 再用 0.6/0.8/1.0 强度扫确认后替换 final。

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