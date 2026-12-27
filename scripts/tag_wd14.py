#!/usr/bin/env python3
"""STEP 3：WD14 (EVA02-Large v3) 自动打 Danbooru tag → 每张图写同名 .txt 字幕

输入：data/03_selected_color/、data/03_selected_manga/
输出：每个图旁边写 <同名>.txt；目录下写 _tag_report.csv 与 _tag_freq.txt

规则：
  - 取 general(category=0) 标签，概率 ≥ TAG_THRESHOLD，按概率降序，最多保留 TAG_MAX_COUNT 个（默认 50）
  - 丢 character(category=4) / rating(category=9)；丢和触发词重名的
  - 彩图：强制删掉 monochrome/greyscale/manga 误判
  - 黑白组：强制补 EXTRA_TAGS_BW（默认 monochrome, greyscale, manga）
  - 第一个词固定为 TRIGGER（配合 dataset.toml 的 keep_tokens=1 锁定）
模型权重：models/wd14/model.onnx + selected_tags.csv（fetch_assets.py 下载）
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from common import D, ENV, M, iter_images, log, open_rgb, trigger_error, trigger_warning

WD14_DIR = M("wd14")
BW_WORDS = {"monochrome", "greyscale", "grayscale", "manga"}


def load_tags(csv_path: Path):
    names, cats = [], []
    with open(csv_path, newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            names.append(row["name"])
            cats.append(int(row["category"]))
    return names, cats


def prepare(img: Image.Image, target: int) -> np.ndarray:
    """按 SmilingWolf/wd-tagger 官方 app.py 的预处理：白底合成→补方→BICUBIC→RGB→BGR，0-255 float32。"""
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    canvas = Image.new("RGBA", img.size, (255, 255, 255, 255))
    canvas.alpha_composite(img)
    img = canvas.convert("RGB")
    m = max(img.size)
    padded = Image.new("RGB", (m, m), (255, 255, 255))
    padded.paste(img, ((m - img.width) // 2, (m - img.height) // 2))
    if m != target:
        padded = padded.resize((target, target), Image.Resampling.BICUBIC)
    arr = np.asarray(padded, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR
    return np.expand_dims(arr, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=[str(D("03_selected_color")), str(D("03_selected_manga"))])
    ap.add_argument("--threshold", type=float, default=float(ENV.get("TAG_THRESHOLD", "0.35")))
    args = ap.parse_args()

    trigger = ENV.get("TRIGGER", "char_lora").strip()
    t_err = trigger_error(trigger)
    if t_err:
        log("tag", f"✗ {t_err}")
        return 1
    t_warn = trigger_warning(trigger)
    if t_warn:
        log("tag", f"⚠ {t_warn}")

    model_path = WD14_DIR / "model.onnx"
    tags_csv = WD14_DIR / "selected_tags.csv"
    if not model_path.is_file() or not tags_csv.is_file():
        log("tag", f"缺 WD14 模型：{model_path} / {tags_csv} → 先跑 scripts/fetch_assets.py")
        return 1

    try:
        import onnxruntime as ort
    except Exception as e:  # noqa: BLE001
        log("tag", f"没装 onnxruntime（{e!r}）→ pip install onnxruntime")
        return 1

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(
        str(model_path), sess_options=so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    in_name = sess.get_inputs()[0].name
    target = int(sess.get_inputs()[0].shape[1])  # 448
    names, cats = load_tags(tags_csv)
    general_idx = [i for i, c in enumerate(cats) if c == 0]

    trigger = ENV.get("TRIGGER", "char_lora").strip()
    spaces = ENV.get("CAPTION_SPACES", "0") == "1"
    extra_bw = [t.strip() for t in ENV.get("EXTRA_TAGS_BW", "monochrome, greyscale, manga").split(",") if t.strip()]
    # 永久特征（发色/瞳色/发饰等）不想被标进去 → 写进 DROP_TAGS，让它们绑到触发词上
    drop_norm = {
        t.strip().lower().replace("_", " ")
        for t in ENV.get("DROP_TAGS", "").split(",")
        if t.strip()
    }
    dropped = Counter()
    max_tags = int(ENV.get("TAG_MAX_COUNT", "50"))
    truncated = 0

    total = 0
    for d in [Path(x) for x in args.dirs]:
        files = iter_images(d)
        if not files:
            continue
        is_bw_dir = "manga" in d.name or "bw" in d.name
        freq = Counter()
        rep_rows = []
        for p in files:
            try:
                img = open_rgb(p)
                x = prepare(img, target)
                probs = sess.run(None, {in_name: x})[0][0].astype(float)
            except Exception as e:  # noqa: BLE001
                log("tag", f"失败 {p.name}: {e!r} → 只写触发词")
                probs = None
            tags = []
            if probs is not None:
                cand = sorted(((names[i], float(probs[i])) for i in general_idx), key=lambda t: -t[1])
                for name, pr in cand:
                    if pr < args.threshold:
                        break
                    low = name.lower()
                    if low == trigger.lower() or low in BW_WORDS:
                        continue
                    if drop_norm and low.replace("_", " ") in drop_norm:
                        dropped[name] += 1
                        continue
                    tags.append(name)
                if max_tags > 0 and len(tags) > max_tags:
                    truncated += 1
                    tags = tags[:max_tags]
            if is_bw_dir:
                for t in extra_bw:
                    if t.lower() not in {x.lower() for x in tags}:
                        tags.append(t)
            parts = [trigger] + tags
            if spaces:
                parts = [t.replace("_", " ") for t in parts]
            txt = ", ".join(parts)
            (d / f"{p.stem}.txt").write_text(txt + "\n", encoding="utf-8")
            freq.update(tags)
            rep_rows.append([p.name, len(tags), ", ".join(tags[:6])])
            total += 1

        with open(d / "_tag_report.csv", "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow(["file", "n_tags", "top6"])
            w.writerows(rep_rows)
        with open(d / "_tag_freq.txt", "w", encoding="utf-8") as fp:
            for t, c in freq.most_common(80):
                fp.write(f"{c}\t{t}\n")
        log("tag", f"{d.name}: {len(files)} 张打好 → 高频 tag 前 10: "
                    + ", ".join(f"{t}×{c}" for t, c in freq.most_common(10)))

    if truncated:
        log("tag", f"{truncated} 张图 WD14 标签超过 TAG_MAX_COUNT={max_tags} → 只保留概率最高的 {max_tags} 个"
                   "（防 75 token 截断并降噪；字幕上限配合 train.sh 的 --max_token_length 225）")
    if dropped:
        log("tag", "按 DROP_TAGS 剔除的 tag（前 20）："
            + ", ".join(f"{t}×{c}" for t, c in dropped.most_common(20)))
    log("tag", f"完成，共 {total} 张字幕")
    log("tag", "提醒：WD14 会错标/漏标（如 detached sleeves、twintails vs two side up、兽耳头饰）——"
               "先扫一眼 _tag_freq.txt / _tag_report.csv；有问题就写进 pipeline.env 的 DROP_TAGS 后重跑 tag+build")
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())