#!/usr/bin/env python3
"""Build a side-by-side contact sheet for epoch_00_baseline + epoch_01..N samples.

Uses the epoch x LoRA-weight-1.0 grid images under each epoch:
  epoch_00_baseline/                     (no LoRA)
  epoch_XX/weights/w_1.0/                 (full eval prompt/seed set)
Legacy fallback: epoch_XX/full_w_1.00/ or direct images in the epoch dir.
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


def images_in(d: Path):
    # Full Cartesian layout: every weight dir (including 1.0) has all prompt/seed images.
    wdir = d / "weights" / REF_DIR
    candidates = []
    if wdir.is_dir():
        candidates.append(wdir)
    # Legacy compatibility for older runs.
    candidates.extend(sorted([x for x in d.iterdir() if x.is_dir() and x.name.startswith("full_w_")]))
    candidates.append(d)
    for src in candidates:
        try:
            imgs = sorted([
                x for x in src.iterdir()
                if x.is_file() and x.suffix.lower() in IMG_EXTS
            ])
        except (FileNotFoundError, NotADirectoryError):
            continue
        if imgs:
            return imgs
    return []


images_per_epoch = {d: images_in(d) for d in EPOCH_DIRS}
EPOCH_DIRS = [d for d in EPOCH_DIRS if images_per_epoch[d]]
if not EPOCH_DIRS:
    raise SystemExit("no images found in any epoch_* dir")

cols = max(len(images_per_epoch[d]) for d in EPOCH_DIRS)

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

for r, d in enumerate(EPOCH_DIRS):
    y = PAD + r * (THUMB_H + header_h + PAD)
    label = d.name.replace("epoch_", "epoch ")
    draw.text((PAD, y + THUMB_H // 2), label, fill="black", font=font)
    imgs = images_per_epoch[d]
    for c, img_path in enumerate(imgs[:cols]):
        x = LABEL_W + c * (THUMB_W + PAD)
        draw.text((x, y + 4), f"#{c + 1}", fill="black", font=font)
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
sheet.save(out, quality=92)
print(out)