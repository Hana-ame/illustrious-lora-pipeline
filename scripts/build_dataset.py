#!/usr/bin/env python3
"""STEP 3b：把 03_selected_color / 03_selected_manga 组装成 sd-scripts 的 04_lora_dataset/

做三件事：
  1) 复制图 + 字幕到 data/04_lora_dataset/color 与 /bw（名字统一成 {TRIGGER}_c_001.png 等）
  2) 自动算两个 subset 的 num_repeats，使「每 epoch 图数」≈ DATASET_EPOCH_IMAGES、彩图占比 ≈ DATASET_COLOR_RATIO
     （对应流程图「全彩 62–65% : 黑白 35–38%」；otanashi v2 = 彩 13×12 + 黑白 48×2 = 252 图/epoch）
  3) 生成 data/04_lora_dataset/dataset.toml（sd-scripts --dataset_config 用的那个 TOML）
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from common import D, ENV, iter_images, log, trigger_error, trigger_warning

EXTS_OK = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)


def _collect(src: Path, dst: Path, prefix: str, trigger: str):
    """清理 dst → 复制图片和字幕 → 返回 (图数, 缺字幕数)"""
    dst.mkdir(parents=True, exist_ok=True)
    for p in dst.iterdir():
        if p.is_file() and p.name != ".gitkeep":
            p.unlink()
    n, miss = 0, 0
    for i, p in enumerate(iter_images(src), 1):
        if p.suffix.lower() not in EXTS_OK:
            continue
        new_stem = f"{trigger}_{prefix}_{i:03d}"
        shutil.copy2(p, dst / f"{new_stem}{p.suffix.lower()}")
        txt = p.with_suffix(".txt")
        if txt.is_file():
            shutil.copy2(txt, dst / f"{new_stem}.txt")
        else:
            (dst / f"{new_stem}.txt").write_text(f"{trigger}\n", encoding="utf-8")
            miss += 1
        n += 1
    return n, miss


def main() -> int:
    trigger = ENV.get("TRIGGER", "char_lora").strip()
    t_err = trigger_error(trigger)
    if t_err:
        log("build", f"✗ {t_err}")
        return 1
    t_warn = trigger_warning(trigger)
    if t_warn:
        log("build", f"⚠ {t_warn}")
    epoch_images = int(ENV.get("DATASET_EPOCH_IMAGES", "252"))
    color_ratio = float(ENV.get("DATASET_COLOR_RATIO", "0.63"))
    max_rep = int(ENV.get("MAX_REPEATS", "30"))
    batch = int(ENV.get("BATCH_SIZE", "2"))
    epochs = int(ENV.get("TRAIN_EPOCHS", "14"))
    res = int(ENV.get("RESOLUTION", "1024"))

    ds = D("04_lora_dataset")
    col_dir, bw_dir = ds / "color", ds / "bw"
    n_c, miss_c = _collect(D("03_selected_color"), col_dir, "c", _safe(trigger))
    n_b, miss_b = _collect(D("03_selected_manga"), bw_dir, "b", _safe(trigger))
    if n_c + n_b == 0:
        log("build", "03_selected_color 和 03_selected_manga 都是空的 → 先跑 upscale.py")
        return 1

    def calc(n: int, share: float) -> int:
        if n == 0:
            return 0
        return max(1, min(max_rep, int(round(epoch_images * share / n))))

    rc = calc(n_c, color_ratio) if n_c else 0
    rb = calc(n_b, 1.0 - color_ratio) if n_b else 0
    if n_c and not n_b:  # 只有彩图
        rc = max(1, min(max_rep, int(round(epoch_images / n_c))))
    if n_b and not n_c:
        rb = max(1, min(max_rep, int(round(epoch_images / n_b))))

    per_epoch = n_c * rc + n_b * rb
    steps = per_epoch // max(1, batch)

    shuffle_str = "true" if ENV.get("SHUFFLE_CAPTION", "1") == "1" else "false"
    keep_tokens = max(1, int(ENV.get("KEEP_TOKENS", "1")))
    cap_dropout = min(1.0, max(0.0, float(ENV.get("CAPTION_DROPOUT", "0.05"))))
    tag_dropout = min(1.0, max(0.0, float(ENV.get("TAG_DROPOUT", "0.0"))))
    drop_lines = ""
    if cap_dropout > 0:
        drop_lines += f"caption_dropout_rate = {cap_dropout:g}\n"
    if tag_dropout > 0:
        drop_lines += f"caption_tag_dropout_rate = {tag_dropout:g}\n"
    subsets = []
    for img_dir, n, r in ((col_dir, n_c, rc), (bw_dir, n_b, rb)):
        if n == 0 or r == 0:
            continue
        subsets.append(
            "[[datasets.subsets]]\n"
            f"image_dir = {json.dumps(str(img_dir))}\n"
            f"num_repeats = {r}\n"
            f"shuffle_caption = {shuffle_str}\n"
            f"keep_tokens = {keep_tokens}\n"
            + drop_lines
            + 'caption_extension = ".txt"\n'
        )

    toml = (
        "[general]\n"
        "enable_bucket = true\n"
        f"min_bucket_reso = {int(ENV.get('MIN_BUCKET', '512'))}\n"
        f"max_bucket_reso = {int(ENV.get('MAX_BUCKET', '1536'))}\n"
        f"bucket_reso_steps = {int(ENV.get('BUCKET_STEP', '64'))}\n"
        "bucket_no_upscale = false\n"
        'caption_extension = ".txt"\n\n'
        "[[datasets]]\n"
        f'resolution = "{res},{res}"\n'
        f"batch_size = {batch}\n\n"
        + "\n".join(subsets)
    )
    (ds / "dataset.toml").write_text(toml, encoding="utf-8")

    total_pct = (n_c * rc / per_epoch * 100) if per_epoch else 0
    summary = [
        f"TRIGGER = {trigger}",
        f"color: {n_c} 张 × repeats {rc} = {n_c * rc}",
        f"bw   : {n_b} 张 × repeats {rb} = {n_b * rb}",
        f"每 epoch 图数 = {per_epoch}  → 每 epoch 步数(bs={batch}) = {steps}",
        f"彩图占比 = {total_pct:.1f}%  (目标 {color_ratio * 100:.0f}%)",
        f"v1 训练 {epochs} epochs → 约 {steps * epochs} 步",
        f"shuffle_caption={shuffle_str} keep_tokens={keep_tokens} caption_dropout={cap_dropout:g} tag_dropout={tag_dropout:g}",
        f"缺字幕自动补触发词：color {miss_c} 张 / bw {miss_b} 张",
        f"dataset.toml → {ds / 'dataset.toml'}",
    ]
    (ds / "_dataset_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    log("build", "\n  " + "\n  ".join(summary))
    if n_c + n_b < 30:
        log("build", f"⚠ 图太少（{n_c + n_b} 张）：能跑但质量没保证，流程图建议 200+ 张（彩 62–65% / 黑白 35–38%）")
    return 0


if __name__ == "__main__":
    sys.exit(main())