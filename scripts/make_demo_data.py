#!/usr/bin/env python3
"""生成一份假的「漫画页 + 官方彩图」演示素材，用来冒烟测试数据步骤（不依赖 GPU/模型）。

    python scripts/make_demo_data.py            # 写到 data/00_raw 与 data/00_official_color
跑完可以 python scripts/split_panels.py && python scripts/dedupe_ccip.py 看看切镜/去重是否正常。
正式训练前请把 data/00_raw、data/00_official_color 里的 demo_* 删掉，放自己的真素材。
"""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw

from common import D


def draw_shape(d: ImageDraw.ImageDraw, box, color, fill=False):
    x0, y0, x1, y1 = box
    kind = random.choice(["ellipse", "rect", "line"])
    pad = 12
    b = (x0 + pad, y0 + pad, x1 - pad, y1 - pad)
    # 填充色块（让彩图的饱和度占比够高，能通过 is_color_image）；黑白页只用黑线
    if fill:
        c = tuple(min(255, v + 140) for v in color) if sum(color) < 300 else color
        cb = (b[0] + 20, b[1] + 20, b[2] - 20, b[3] - 20)
        if kind == "ellipse":
            d.ellipse(cb, fill=c)
        elif kind == "rect":
            d.rectangle(cb, fill=c)
        else:
            d.polygon([(cb[0], cb[3]), (cb[2], cb[1]), (cb[2], cb[3])], fill=c)
    if kind == "ellipse":
        d.ellipse(b, outline=color, width=6)
    elif kind == "rect":
        d.rectangle(b, outline=color, width=6)
    else:
        d.line((b[0], b[3], b[2], b[1]), fill=color, width=6)


def manga_page(path: Path, color: bool, seed: int = 1):
    random.seed(seed)
    W, H = 1200, 1700
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    # 4 个格子：第一行整幅，第二行左右两格，第三行整幅（白边 20–40px，符合投影切分）
    boxes = [(40, 40, 1160, 520), (40, 560, 590, 1000), (610, 560, 1160, 1000), (40, 1040, 1160, 1660)]
    for i, b in enumerate(boxes):
        d.rectangle(b, outline=(0, 0, 0), width=5)
        c = (random.randint(0, 160), random.randint(0, 160), random.randint(0, 160)) if color else (0, 0, 0)
        draw_shape(d, b, c, fill=color)
        # 画个“头”方便视觉区分
        cx = (b[0] + b[2]) // 2
        cy = (b[1] + b[3]) // 2
        d.ellipse((cx - 70, cy - 70, cx + 70, cy + 70), outline=(0, 0, 0) if color else c, width=8)
    im.save(path, quality=95)


def main() -> None:
    raw, off = D("00_raw"), D("00_official_color")
    raw.mkdir(parents=True, exist_ok=True)
    off.mkdir(parents=True, exist_ok=True)
    manga_page(raw / "demo_page_color.jpg", color=True, seed=1)
    manga_page(raw / "demo_page_bw.jpg", color=False, seed=2)
    # 官方彩图：一张整图
    random.seed(3)
    im = Image.new("RGB", (1248, 1824), (245, 240, 235))
    d = ImageDraw.Draw(im)
    d.rectangle((40, 40, 1208, 1784), outline=(20, 20, 20), width=6)
    for _ in range(6):
        draw_shape(d, (80, 80, 1168, 1744), (random.randint(0, 220), random.randint(0, 220), random.randint(0, 220)))
    d.ellipse((474, 612, 774, 912), outline=(30, 30, 30), width=10)
    im.save(off / "demo_official_color.png")
    print(f"demo 素材写好了：{raw} / {off}（正式训练前删掉 demo_* 文件）")


if __name__ == "__main__":
    main()