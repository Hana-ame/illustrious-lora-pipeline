#!/usr/bin/env python3
"""Build a side-by-side contact sheet for epoch_00_baseline + epoch_01..N samples.

Uses the full-prompt reference images at LoRA weight 1.0 (full_w_*) per epoch.
"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/samples")
EPOCH_DIRS = []
for p in sorted(ROOT.iterdir()):
    if p.is_dir() and p.name.startswith("epoch_"):
        EPOCH_DIRS.append(p)
if not EPOCH_DIRS:
    raise SystemExit(f"no epoch_* dirs under {ROOT}")

def images_in(d):
    # New runs store the full 8-prompt reference at weight 1.0 under full_w_*;
    # older/simple runs store images directly in the epoch dir.
    full_dirs = sorted([x for x in d.iterdir() if x.is_dir() and x.name.startswith("full_w_")])
    src = full_dirs[-1] if full_dirs else d
    return sorted([x for x in src.iterdir() if x.is_file() and x.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")])

cols = max(len(images_in(d)) for d in EPOCH_DIRS)
if cols == 0:
    raise SystemExit("no images found")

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
    imgs = images_in(d)
    for c, img_path in enumerate(imgs[:cols]):
        x = LABEL_W + c * (THUMB_W + PAD)
        draw.text((x, y + 4), f"#{c + 1}", fill="black", font=font)
        try:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((THUMB_W, THUMB_H))
            sheet.paste(im, (x + (THUMB_W - im.width) // 2, y + header_h))
        except Exception as e:
            draw.text((x, y + header_h + 4), f"ERR {e}", fill="red", font=font)

out = ROOT / "epoch_00-05_compare.jpg"
sheet.save(out, quality=92)
print(out)