#!/usr/bin/env python3
"""STEP 2：GPU 超分（RealESRGAN_x4plus_anime_6B）+ 按彩/黑白分流

输入：data/02_candidates/（若存在 data/00_pick.txt 则只处理清单里的文件）
输出：data/03_selected_color/  （彩图）
      data/03_selected_manga/  （黑白/线稿）
规则：短边 < UPSCALE_MIN_SIDE(1024) 才超分 ×4；超分后长边 > UPSCALE_MAX_SIDE 缩回。
      模型不在 / 依赖缺失 → 记 warning、原图照抄（不阻断流程）。
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common import D, ENV, M, is_color_image, iter_images, log, open_rgb


def _clear_dir(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    for p in d.iterdir():
        if p.is_file() and p.name != ".gitkeep":
            p.unlink()


class Upscaler:
    """用 spandrel 加载 RealESRGAN_x4plus_anime_6B.pth；无模型/无依赖返回 None。"""

    def __init__(self, model_path: Path):
        import torch
        from spandrel import ModelLoader

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.desc = ModelLoader().load_from_file(str(model_path))
        self.desc.eval()
        self.desc.to(self.device)
        if self.device.type == "cuda":
            self.desc.half()
        self.scale = int(round(float(getattr(self.desc, "scale", 4) or 4)))

    def _infer(self, arr: np.ndarray) -> np.ndarray:
        torch = self.torch
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            t = t.half()
        with torch.no_grad():
            out = self.desc(t)
        out = out.squeeze(0).float().permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        return out

    def upscale(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        h, w, _ = arr.shape
        s = self.scale
        # 小图一次推；大图分块（512 tile + 32 重叠，只贴核心区避免接缝）
        if h * w <= 900_000:
            out = self._infer(arr)
        else:
            tile, ov = 512, 32
            out = np.zeros((h * s, w * s, 3), dtype=np.float32)
            for y in range(0, h, tile):
                for x in range(0, w, tile):
                    y1, x1 = min(h, y + tile), min(w, x + tile)
                    y0, x0 = max(0, y - ov), max(0, x - ov)
                    yy1, xx1 = min(h, y1 + ov), min(w, x1 + ov)
                    sub = self._infer(arr[y0:yy1, x0:xx1])
                    cy, cx = (y - y0) * s, (x - x0) * s
                    ch, cw = (y1 - y) * s, (x1 - x) * s
                    out[y * s : y * s + ch, x * s : x * s + cw] = sub[cy : cy + ch, cx : cx + cw]
        out8 = (out * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
        return Image.fromarray(out8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(D("02_candidates")))
    ap.add_argument("--pick", default=str(D("00_pick.txt")))
    ap.add_argument("--out-color", default=str(D("03_selected_color")))
    ap.add_argument("--out-manga", default=str(D("03_selected_manga")))
    args = ap.parse_args()

    src = Path(args.input)
    out_col, out_bw = Path(args.out_color), Path(args.out_manga)
    files = iter_images(src)

    pick = Path(args.pick)
    if pick.is_file():
        names = {ln.strip() for ln in pick.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
        if names:
            files = [f for f in files if f.name in names]
            log("upscale", f"按 00_pick.txt 过滤 → {len(files)} 张")
    if not files:
        log("upscale", f"{src} 里没有图（或 00_pick.txt 名单全部对不上）")
        return 1

    _clear_dir(out_col)
    _clear_dir(out_bw)

    min_side = int(ENV.get("UPSCALE_MIN_SIDE", "1024"))
    max_side = int(ENV.get("UPSCALE_MAX_SIDE", "4096"))
    do_up = ENV.get("ENABLE_UPSCALE", "1") == "1"
    model_path = M(ENV.get("ESRGAN_FILE", "RealESRGAN_x4plus_anime_6B.pth"))

    up = None
    if do_up and model_path.is_file():
        try:
            up = Upscaler(model_path)
            log("upscale", f"RealESRGAN 已加载：{model_path.name} scale={up.scale} device={up.device}")
        except Exception as e:  # noqa: BLE001
            log("upscale", f"加载 {model_path.name} 失败（{e!r}）→ 本次不超分，原图照抄")
            up = None
    elif do_up:
        log("upscale", f"没找到模型 {model_path} → 本次不超分，原图照抄（先跑 fetch_assets.py）")

    rows = []
    n_up = 0
    for p in files:
        try:
            img = open_rgb(p)
        except Exception as e:  # noqa: BLE001
            log("upscale", f"打不开 {p.name}: {e!r}")
            continue
        # split_panels.py 会给 data/00_official_color/ 的图加 official__ 前缀；
        # 官方彩图不再用饱和度阈值重猜（白底/冷色/黑白服装立绘容易被误判成黑白）。
        forced_official = p.name.startswith("official__")
        col, sat = (True, 1.0) if forced_official else is_color_image(img)
        dst_dir = out_col if col else out_bw
        w0, h0 = img.size
        img2 = img
        upscaled = 0
        if up is not None and min(w0, h0) < min_side:
            try:
                img2 = up.upscale(img)
                upscaled = 1
                n_up += 1
                if max(img2.size) > max_side:
                    k = max_side / max(img2.size)
                    img2 = img2.resize((int(img2.width * k), int(img2.height * k)), Image.Resampling.LANCZOS)
            except Exception as e:  # noqa: BLE001
                log("upscale", f"超分失败 {p.name}: {e!r} → 原图照抄")
                img2 = img
                upscaled = 0
        if upscaled:
            dst = dst_dir / f"{p.stem}.png"
            img2.save(dst, optimize=False)
        else:
            dst = dst_dir / p.name
            shutil.copy2(p, dst)
        rows.append([p.name, dst.name, "color" if col else "manga", w0, h0, img2.width, img2.height, upscaled])

    with open(D("_upscale_report.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["src", "dst", "kind", "w0", "h0", "w1", "h1", "upscaled"])
        w.writerows(rows)

    n_c = sum(1 for r in rows if r[2] == "color")
    n_b = len(rows) - n_c
    log("upscale", f"完成 {len(rows)} 张（彩 {n_c} → 03_selected_color，黑白 {n_b} → 03_selected_manga；超分 {n_up} 张）")
    return 0


if __name__ == "__main__":
    sys.exit(main())