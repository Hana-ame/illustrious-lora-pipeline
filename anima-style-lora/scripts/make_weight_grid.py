#!/usr/bin/env python3
"""Build one LoRA multiplier-sweep contact sheet per epoch.

Layout per epoch (epoch_XX/epoch_XX_weight_sweep.jpg):
  rows: base (no LoRA, from epoch_00_baseline) + weights sorted ascending
  cols: fixed prompt/seed lines from configs/eval_prompts.txt (sorted by seed)
"""
import os
import re
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/samples")
IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp")
THUMB_W = 256
THUMB_H = 384
LABEL_W = 112
PAD = 8
HEADER_H = 30


def images_in(d: Path):
    return sorted([x for x in d.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXTS])


def seed_from_name(p: Path):
    """anima_minimal_inference.py saves as <timeflag>_<seed>.png."""
    m = re.search(r"_(\d+)(?:_[^_]*)?\.(?:png|jpe?g|webp)$", p.name, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def label_font(size=16):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def weight_from_dir(d: Path):
    try:
        return float(d.name[2:])
    except ValueError:
        return None


def main():
    if not ROOT.is_dir():
        raise SystemExit(f"samples root not found: {ROOT}")

    baseline_dirs = sorted(
        p for p in ROOT.iterdir()
        if p.is_dir() and "baseline" in p.name and images_in(p)
    )
    baseline_by_seed = {}
    if baseline_dirs:
        for p in images_in(baseline_dirs[0]):
            seed = seed_from_name(p)
            if seed is not None:
                baseline_by_seed[seed] = p
    else:
        print(f"[weight-grid] warning: no baseline dir with images under {ROOT}")

    epoch_dirs = sorted(
        p for p in ROOT.iterdir()
        if p.is_dir() and p.name.startswith("epoch_")
        and (p / "weights").is_dir()
    )
    if not epoch_dirs:
        raise SystemExit(f"no epoch_*/weights dirs under {ROOT}")

    font = label_font(16)
    made = []
    for epoch_dir in epoch_dirs:
        wdirs = []
        for d in (epoch_dir / "weights").iterdir():
            if d.is_dir() and d.name.startswith("w_"):
                val = weight_from_dir(d)
                if val is not None and images_in(d):
                    wdirs.append((val, d))
        wdirs.sort(key=lambda t: t[0])
        if not wdirs:
            print(f"[weight-grid] skip {epoch_dir.name}: no images in weights/w_*")
            continue

        maps = []
        all_seeds = set()
        for val, d in wdirs:
            m = {}
            for p in images_in(d):
                seed = seed_from_name(p)
                if seed is not None:
                    m[seed] = p
            maps.append((val, m))
            all_seeds.update(m.keys())
        cols = sorted(all_seeds)
        if not cols:
            print(f"[weight-grid] skip {epoch_dir.name}: no seed in filenames")
            continue

        rows = []
        if baseline_by_seed:
            rows.append(("base", baseline_by_seed))
        for val, m in maps:
            rows.append((f"w {val:.2f}", m))

        W = LABEL_W + len(cols) * (THUMB_W + PAD) + PAD
        H = HEADER_H + PAD + len(rows) * (THUMB_H + PAD) + PAD
        sheet = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(sheet)

        for c, seed in enumerate(cols):
            x = LABEL_W + c * (THUMB_W + PAD)
            draw.text((x, PAD + 4), f"seed {seed}", fill="black", font=font)

        for r, (label, mapping) in enumerate(rows):
            y = HEADER_H + PAD + r * (THUMB_H + PAD)
            draw.text((PAD, y + THUMB_H // 2), label, fill="black", font=font)
            for c, seed in enumerate(cols):
                img_path = mapping.get(seed)
                x = LABEL_W + c * (THUMB_W + PAD)
                if img_path is None:
                    draw.text((x, y + 4), "missing", fill="red", font=font)
                    continue
                try:
                    im = Image.open(img_path).convert("RGB")
                    im.thumbnail((THUMB_W, THUMB_H))
                    sheet.paste(im, (x + (THUMB_W - im.width) // 2, y))
                except Exception as e:
                    draw.text((x, y + 4), f"ERR {e}", fill="red", font=font)

        out = epoch_dir / f"{epoch_dir.name}_weight_sweep.jpg"
        tmp_out = out.with_name(out.name + ".tmp")
        sheet.save(tmp_out, format="JPEG", quality=92)
        os.replace(tmp_out, out)
        made.append(out)
        print(out)

    if not made:
        raise SystemExit("[weight-grid] no sheets created")


if __name__ == "__main__":
    main()