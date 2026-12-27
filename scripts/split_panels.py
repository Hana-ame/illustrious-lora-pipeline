#!/usr/bin/env python3
"""STEP 1a：自动切镜（白边投影 + 递归切分）

输入：data/00_raw/（漫画页 / 杂图，任意尺寸）
      data/00_official_color/（干净官方彩图，原样直通不切）
输出：data/01_panels/  <生>_p01.png ... 或原样文件
      data/01_panels/_split_report.csv

算法：灰度 → 找「几乎全白」的行/列投影带 → 每次挑最靠近中心的空白带递归切两半
      → 每格回原图坐标裁剪。没有白边的满版页切成 1 块就原样拷贝。
不依赖 cv2，只用 PIL + numpy。
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common import D, ENV, iter_images, log, open_rgb

INK_THRESHOLD = 238        # 灰度 < 238 视为墨（纸白一般 250+）
GUTTER_INK_FRAC = 0.004    # 一行/列墨占比 < 它 → 空白槽
MIN_GUTTER_FRAC = 0.012    # 空白槽最小宽度（占分析图长边）
ANALYSIS_MAX_SIDE = 900    # 分析用缩略图长边
MIN_INK_FRAC = 0.002       # 整格墨占比 < 它 → 空白，丢


def _analyze(img: Image.Image):
    w, h = img.size
    scale = min(1.0, ANALYSIS_MAX_SIDE / max(w, h))
    nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    g = img.convert("L").resize((nw, nh), Image.Resampling.BILINEAR)
    return (np.asarray(g, dtype=np.uint8) < INK_THRESHOLD), scale


def _bands(frac, thr, min_len):
    mask = frac < thr
    bands, s = [], None
    for i, m in enumerate(mask):
        if m and s is None:
            s = i
        if (not m) and s is not None:
            if i - s >= min_len:
                bands.append((s, i))
            s = None
    if s is not None and len(mask) - s >= min_len:
        bands.append((s, len(mask)))
    return bands


def _split(ink: np.ndarray, box, min_side: int, depth: int = 0, max_depth: int = 8):
    """box=(x0,y0,x1,y1) 分析尺度；返回叶子 box 列表"""
    x0, y0, x1, y1 = box
    sub = ink[y0:y1, x0:x1]
    h, w = sub.shape
    if h < min_side or w < min_side or depth >= max_depth:
        return [box]
    cuts = []
    min_g = max(3, int(round(MIN_GUTTER_FRAC * max(h, w))))
    # 横切：切完上下两块都还得 ≥ min_side 才有效
    for s, e in _bands(sub.mean(axis=1), GUTTER_INK_FRAC, min_g):
        c = (s + e) // 2
        if s > 0 and e < h and c >= min_side and h - c >= min_side:
            cuts.append(("y", c, abs(c - h / 2.0)))
    # 纵切：左右两块都 ≥ min_side
    for s, e in _bands(sub.mean(axis=0), GUTTER_INK_FRAC, min_g):
        c = (s + e) // 2
        if s > 0 and e < w and c >= min_side and w - c >= min_side:
            cuts.append(("x", c, abs(c - w / 2.0)))
    if not cuts:
        return [box]
    axis, c, _ = min(cuts, key=lambda t: t[2])
    if axis == "y":
        return _split(ink, (x0, y0, x1, y0 + c), min_side, depth + 1, max_depth) + _split(
            ink, (x0, y0 + c, x1, y1), min_side, depth + 1, max_depth
        )
    return _split(ink, (x0, y0, x0 + c, y1), min_side, depth + 1, max_depth) + _split(
        ink, (x0 + c, y0, x1, y1), min_side, depth + 1, max_depth
    )


def find_panels(img: Image.Image, min_side_px: int):
    ink, scale = _analyze(img)
    H, W = ink.shape
    boxes = _split(ink, (0, 0, W, H), max(3, int(round(min_side_px * scale))))
    ow, oh = img.size
    out = []
    for (x0, y0, x1, y1) in boxes:
        sub = ink[y0:y1, x0:x1]
        if sub.size == 0 or float(sub.mean()) < MIN_INK_FRAC:
            continue
        ox0 = max(0, min(ow, int(round(x0 / scale))))
        oy0 = max(0, min(oh, int(round(y0 / scale))))
        ox1 = max(0, min(ow, int(round(x1 / scale))))
        oy1 = max(0, min(oh, int(round(y1 / scale))))
        if (ox1 - ox0) < min_side_px or (oy1 - oy0) < min_side_px:
            continue
        out.append((ox0, oy0, ox1, oy1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(D("00_raw")))
    ap.add_argument("--official", default=str(D("00_official_color")))
    ap.add_argument("--out", default=str(D("01_panels")))
    ap.add_argument("--min-side", type=int, default=int(ENV.get("MIN_PANEL_SIDE_PX", "256")))
    args = ap.parse_args()

    raw, official, out = Path(args.raw), Path(args.official), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    # 1) 官方彩图：原样直通
    for f in iter_images(official):
        dst = out / f"official__{f.name}"
        if not dst.exists():
            shutil.copy2(f, dst)
        rows.append([f.name, dst.name, "official", 0, 0, *Image.open(f).size])
    log("split", f"official_color 直通 {len(iter_images(official))} 张")

    # 2) 待切素材
    files = iter_images(raw)
    n_split = 0
    for f in files:
        try:
            img = open_rgb(f)
        except Exception as e:  # noqa: BLE001
            log("split", f"打不开 {f.name}: {e}")
            continue
        boxes = find_panels(img, args.min_side)
        # 只切出一块且几乎覆盖全图 → 原样拷贝（不重编码）
        if len(boxes) == 1 and (boxes[0][2] - boxes[0][0]) * (boxes[0][3] - boxes[0][1]) >= 0.85 * img.width * img.height:
            boxes = []
        if not boxes:
            dst = out / f.name
            if not dst.exists():
                shutil.copy2(f, dst)
            rows.append([f.name, dst.name, "whole", 0, 0, img.width, img.height])
            continue
        for i, (x0, y0, x1, y1) in enumerate(boxes, 1):
            dst = out / f"{f.stem}_p{i:02d}.png"
            img.crop((x0, y0, x1, y1)).save(dst, optimize=False)
            rows.append([f.name, dst.name, "panel", x0, y0, x1 - x0, y1 - y0])
        n_split += 1

    rep = out / "_split_report.csv"
    with open(rep, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["src", "out", "kind", "x", "y", "w", "h"])
        w.writerows(rows)

    n_out = len(iter_images(out))
    log("split", f"raw {len(files)} 张 → 切开 {n_split} 张 → 01_panels 共 {n_out} 张；报告 {rep.name}")
    if n_out == 0:
        log("split", "没有任何输出！检查 data/00_raw 是否为空。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())