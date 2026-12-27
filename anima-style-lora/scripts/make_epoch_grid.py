#!/usr/bin/env python3
"""Build a side-by-side contact sheet for epoch_00_baseline + epoch_01..N samples.

Uses the epoch x LoRA-weight-1.0 grid images under each epoch:
  epoch_00_baseline/                     (no LoRA)
  epoch_XX/weights/w_1.00/               (full eval prompt/seed set)
Legacy fallback: epoch_XX/full_w_1.00/ or direct images in the epoch dir.
Columns are ordered by seed parsed from filenames so every row aligns.
"""
import os
import re
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/samples")
IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp")
REF_WEIGHT = float(os.environ.get("REFERENCE_LORA_MULTIPLIER", "1.0"))
REF_DIR = f"w_{REF_WEIGHT:.2f}"

EPOCH_DIRS = []
for p in sorted(ROOT.iterdir()):
    if p.is_dir() and p.name.startswith("epoch_"):
        EPOCH_DIRS.append(p)
if not EPOCH_DIRS:
    raise SystemExit(f"no epoch_* dirs under {ROOT}")


def seed_from_name(p: Path):
    """anima_minimal_inference.py saves as <timeflag>_<seed>.png."""
    m = re.search(r"_(\d+)(?:_[^_]*)?\.(?:png|jpe?g|webp)$", p.name, re.IGNORECASE)
    return int(m.group(1)) if m else None


def images_in(d: Path):
    # Full Cartesian layout: every weight dir (including 1.00) has all prompt/seed images.
    wdir = d / "weights" / REF_DIR
    candidates = []
    if wdir.is_dir():
        candidates.append(wdir)
    # Legacy compatibility for older runs.
    candidates.extend(sorted([x for x in d.iterdir() if x.is_dir() and x.name.startswith("full_w_")]))
    candidates.append(d)
    for src in candidates:
        try:
            imgs = [
                x for x in src.iterdir()
                if x.is_file() and x.suffix.lower() in IMG_EXTS
            ]
        except (FileNotFoundError, NotADirectoryError):
            continue
        if imgs:
            return imgs
    return []


def image_map(d: Path):
    """Map seed -> image path (fallback to filename order only for legacy unseeded names)."""
    imgs = images_in(d)
    m = {}
    for p in imgs:
        seed = seed_from_name(p)
        if seed is not None and seed not in m:
            m[seed] = p
    if m:
        return m
    return {i: p for i, p in enumerate(sorted(imgs))}


EPOCH_DIRS = [d for d in EPOCH_DIRS if images_in(d)]
if not EPOCH_DIRS:
    raise SystemExit("no images found in any epoch_* dir")

image_maps = {d: image_map(d) for d in EPOCH_DIRS}
all_seeds = sorted({seed for m in image_maps.values() for seed in m})
cols = len(all_seeds)

THUMB_W = 256
THUMB_H = 384
LABEL_W = 96
PAD = 8
header_h = 30
rows = len(EPOCH_DIRS)
W = LABEL_W + cols * (THUMB_W + PAD) + PAD
H = rows * (THUMB_H + header_h + PAD) + PAD
sheet = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
except Exception:
    font = ImageFont.load_default()

for c, seed in enumerate(all_seeds):
    x = LABEL_W + c * (THUMB_W + PAD)
    draw.text((x, PAD + 4), f"seed {seed}", fill="black", font=font)

for r, d in enumerate(EPOCH_DIRS):
    y = PAD + r * (THUMB_H + header_h + PAD)
    label = d.name.replace("epoch_", "epoch ")
    draw.text((PAD, y + THUMB_H // 2), label, fill="black", font=font)
    mapping = image_maps[d]
    for c, seed in enumerate(all_seeds):
        x = LABEL_W + c * (THUMB_W + PAD)
        img_path = mapping.get(seed)
        if img_path is None:
            draw.text((x, y + header_h + 4), "missing", fill="red", font=font)
            continue
        try:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((THUMB_W, THUMB_H))
            sheet.paste(im, (x + (THUMB_W - im.width) // 2, y + header_h))
        except Exception as e:
            draw.text((x, y + header_h + 4), f"ERR {e}", fill="red", font=font)

epoch_nums = []
for d in EPOCH_DIRS:
    m = re.match(r"epoch_(\d+)$", d.name)
    if m:
        epoch_nums.append(int(m.group(1)))
last_epoch = max(epoch_nums) if epoch_nums else len(EPOCH_DIRS)
out = ROOT / f"epoch_00-{last_epoch:02d}_compare.jpg"
tmp_out = out.with_name(out.name + ".tmp")
sheet.save(tmp_out, format="JPEG", quality=92)
os.replace(tmp_out, out)
print(out)