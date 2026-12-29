#!/usr/bin/env python3
"""
build_grids.py — 增量/全量对比拼图生成器（保持原图宽高比，绝不压扁竖图）
- 每 epoch 对比拼图：行=12 条 prompt，列=[Baseline, w=0.8, w=1.0, w=1.2]
- 跨 epoch 总览拼图：行=12 条 prompt，列=[Baseline, epoch 10/20 等已保存 checkpoint]（默认取 w=1.0）
支持 --epoch N 增量只拼单轮，告别 O(N^2) 重复拼图。
"""
import argparse
import os
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


def detect_cell_dims(
    rows: List[Tuple[str, List[Optional[Path]]]],
    cell_width: int,
) -> Tuple[int, int]:
    """根据首张可用样本图自动计算保持原宽高比的 (cell_w, cell_h)"""
    for _, paths in rows:
        for p in paths:
            if p is not None and p.is_file():
                with Image.open(p) as im:
                    w, h = im.size
                    if w > 0 and h > 0:
                        cell_h = max(64, int(round(cell_width * (h / float(w)))))
                        return cell_width, cell_h
    return cell_width, cell_width


def open_thumb(path: Optional[Path], cell_w: int, cell_h: int) -> Image.Image:
    if path is None or not path.is_file():
        placeholder = Image.new("RGB", (cell_w, cell_h), (34, 36, 42))
        draw = ImageDraw.Draw(placeholder)
        draw.text((12, cell_h // 2 - 8), "MISSING", fill=(180, 90, 90), font=load_font(16))
        return placeholder
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (cell_w, cell_h):
            im = im.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        return im


def build_grid_image(
    rows: List[Tuple[str, List[Optional[Path]]]],
    col_headers: List[str],
    out_path: Path,
    cell_size: int = 384,
    pad: int = 8,
    header_h: int = 44,
    row_label_w: int = 96,
) -> None:
    n_rows = len(rows)
    n_cols = len(col_headers)
    if n_rows == 0 or n_cols == 0:
        return

    cell_w, cell_h = detect_cell_dims(rows, cell_size)
    canvas_w = row_label_w + n_cols * (cell_w + pad) + pad
    canvas_h = header_h + n_rows * (cell_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    font_hdr = load_font(20)
    font_row = load_font(18)

    # 列标题
    for c_idx, title in enumerate(col_headers):
        x = row_label_w + pad + c_idx * (cell_w + pad)
        draw.text((x + 8, 10), title, fill=(235, 238, 245), font=font_hdr)

    # 行内容
    for r_idx, (row_label, paths) in enumerate(rows):
        y = header_h + pad + r_idx * (cell_h + pad)
        draw.text((12, y + cell_h // 2 - 10), row_label, fill=(210, 215, 225), font=font_row)
        for c_idx, p in enumerate(paths):
            x = row_label_w + pad + c_idx * (cell_w + pad)
            tile = open_thumb(p, cell_w, cell_h)
            canvas.paste(tile, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.jpg")
    canvas.save(tmp_path, format="JPEG", quality=92, optimize=True)
    os.replace(tmp_path, out_path)
    print(f"[GRID] 已生成 ({cell_w}x{cell_h}/格): {out_path}")


def discover_prompt_keys(samples_dir: Path) -> List[str]:
    base_dir = samples_dir / "epoch_00_baseline"
    if base_dir.is_dir():
        keys = sorted(p.name for p in base_dir.glob("*.png"))
        if keys:
            return keys
    for sub in sorted(samples_dir.glob("epoch_*/w_*")):
        keys = sorted(p.name for p in sub.glob("*.png"))
        if keys:
            return keys
    return []


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="增量/全量生成每 epoch 对比拼图与跨 epoch 总览图")
    p.add_argument("--samples_dir", type=str, required=True)
    p.add_argument("--weights", type=float, nargs="+", default=[0.8, 1.0, 1.2])
    p.add_argument("--overview_weight", type=float, default=1.0)
    p.add_argument("--epoch", type=int, default=None, help="仅增量生成指定 epoch 的拼图")
    p.add_argument("--max_epochs", type=int, default=20)
    p.add_argument("--cell_size", type=int, default=384, help="每格目标宽度，高度按原图宽高比自动计算")
    p.add_argument("--force", action="store_true", default=False)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    samples_dir = Path(args.samples_dir)
    grids_dir = samples_dir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    keys = discover_prompt_keys(samples_dir)
    if not keys:
        raise RuntimeError(f"在 {samples_dir} 中未找到任何评测 PNG 图片")

    base_dir = samples_dir / "epoch_00_baseline"
    target_epochs = [args.epoch] if args.epoch is not None else list(range(1, args.max_epochs + 1))

    # 1. 每 epoch 对比拼图（Baseline + 各权重列）
    for ep in target_epochs:
        ep_dir = samples_dir / f"epoch_{ep:02d}"
        if not ep_dir.is_dir():
            print(f"[SKIP] 未找到 epoch {ep:02d} 目录: {ep_dir}")
            continue
        out_file = grids_dir / f"epoch_{ep:02d}_compare.jpg"
        if out_file.is_file() and not args.force:
            print(f"[SKIP] 已存在（加 --force 重建）: {out_file}")
            continue
        headers = ["Baseline"] + [f"Ep{ep:02d} w={w:.1f}" for w in args.weights]
        rows = []
        for k in keys:
            label = k.split("_")[0]
            row_paths = [base_dir / k] + [ep_dir / f"w_{w:.1f}" / k for w in args.weights]
            rows.append((label, row_paths))
        build_grid_image(rows, headers, out_file, cell_size=args.cell_size)

    # 2. 跨 epoch 总览拼图（仅在非单 epoch 模式下生成）
    if args.epoch is None:
        avail_eps = [
            ep for ep in range(1, args.max_epochs + 1)
            if (samples_dir / f"epoch_{ep:02d}" / f"w_{args.overview_weight:.1f}").is_dir()
        ]
        if avail_eps:
            ov_file = grids_dir / f"overview_all_epochs_w{args.overview_weight:.1f}.jpg"
            headers = ["Baseline"] + [f"Ep{ep:02d}" for ep in avail_eps]
            rows = []
            for k in keys:
                label = k.split("_")[0]
                row_paths = [base_dir / k] + [
                    samples_dir / f"epoch_{ep:02d}" / f"w_{args.overview_weight:.1f}" / k
                    for ep in avail_eps
                ]
                rows.append((label, row_paths))
            build_grid_image(rows, headers, ov_file, cell_size=min(args.cell_size, 320))


if __name__ == "__main__":
    main()
