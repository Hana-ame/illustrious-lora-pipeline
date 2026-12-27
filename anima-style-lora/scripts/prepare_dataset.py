#!/usr/bin/env python3
"""Build the normalized Anima training dataset from downloaded e-hentai originals.

Reads   data/00_raw_original/ (files named 0001_*.png etc.)
Writes  data/01_dataset/tsukiyo_###.<ext>   (normalized copies)
        data/training/dataset.toml          (sd-scripts dataset config)
        data/01_dataset/_dataset_stats.json
        data/training/_dataset_summary.txt

The trigger token is `tsukiyo_style`; captions are written next to images by
scripts/tag_wd14.py (same basename + .txt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "00_raw_original"
DST = ROOT / "data" / "01_dataset"
TRAIN_DIR = ROOT / "data" / "training"
MANIFEST = ROOT / "data" / ".state" / "ehentai_originals_manifest.json"
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
TRIGGER = "tsukiyo_style"
MIN_SIDE = 384
RESOLUTION = 1024
MAX_BUCKET = 1536
MIN_BUCKET = 512
EPOCHS_DEFAULT = 5
BATCH_DEFAULT = 1
# Keep caption dropout disabled: train_anima_lora.sh uses --cache_text_encoder_outputs,
# which conflicts with dynamic caption dropout in sd-scripts.
CAPTION_DROPOUT = 0.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_mb(n: int) -> str:
    return f"{n / 1048576:.1f} MB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(RAW))
    ap.add_argument("--dst", default=str(DST))
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--allow-partial", action="store_true",
                    help="build from whatever is downloaded even if manifest is not 435/435")
    ap.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=BATCH_DEFAULT)
    ap.add_argument("--require-manifest-done", action="store_true",
                    help="only include files that the manifest marks done")
    ap.add_argument("--clean", action="store_true",
                    help="delete existing tsukiyo_* images/captions in dst before rebuilding")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for p in dst.iterdir():
            if p.is_file() and p.name.startswith("tsukiyo_"):
                p.unlink()

    manifest = None
    expected_total = None
    manifest_done = {}
    if Path(args.manifest).is_file():
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        expected_total = len(manifest.get("galleryLinks", [])) or None
        for k, v in (manifest.get("images") or {}).items():
            if isinstance(v, dict) and v.get("status") == "done" and v.get("file"):
                manifest_done[int(k)] = v

    raw_files = sorted(
        p for p in src.iterdir()
        if p.is_file() and p.suffix.lower() in EXTS and re.match(r"^\d{4}_", p.name)
    )
    print(f"[prepare] raw files found: {len(raw_files)} (src={src})", flush=True)
    if expected_total and len(raw_files) < expected_total and not args.allow_partial:
        print(f"[prepare] ERROR: only {len(raw_files)}/{expected_total} raw files; rerun with --allow-partial for a partial build", flush=True)
        return 2
    if expected_total and len(raw_files) != expected_total:
        print(f"[prepare] WARNING: raw files {len(raw_files)} != gallery total {expected_total}", flush=True)

    seen_hash = {}
    records = []
    duplicates = []
    skipped = []
    missing_indices = []

    for p in raw_files:
        m = re.match(r"^(\d+)_", p.name)
        idx = int(m.group(1)) if m else None
        if args.require_manifest_done and manifest_done and idx not in manifest_done:
            skipped.append({"file": p.name, "reason": "not marked done in manifest"})
            continue
        try:
            with Image.open(p) as im:
                im.load()
                w, h = im.size
                mode = im.mode
                fmt = im.format
        except Exception as e:  # noqa: BLE001
            skipped.append({"file": p.name, "reason": f"unreadable: {e}"})
            continue
        if min(w, h) < MIN_SIDE:
            skipped.append({"file": p.name, "reason": f"too small: {w}x{h} < {MIN_SIDE}px shorter side"})
            continue
        digest = sha256(p)
        if digest in seen_hash:
            duplicates.append({"file": p.name, "same_as": seen_hash[digest], "sha256": digest})
            continue
        seen_hash[digest] = p.name
        new_stem = f"tsukiyo_{len(records) + 1:03d}"
        new_path = dst / f"{new_stem}{p.suffix.lower()}"
        shutil.copy2(p, new_path)
        # Keep an existing caption only if this exact normalized image already existed and is unchanged.
        records.append({
            "stem": new_stem,
            "raw_file": p.name,
            "index": idx,
            "image": new_path.name,
            "width": w,
            "height": h,
            "mode": mode,
            "format": fmt,
            "bytes": p.stat().st_size,
            "sha256": digest,
        })

    # Any missing manifest indices (expected 1..N)
    present_idx = {r["index"] for r in records if r["index"] is not None}
    raw_idx = {int(re.match(r"^(\d+)_", p.name).group(1)) for p in raw_files if re.match(r"^\d+_", p.name)}
    if expected_total:
        missing_indices = [i for i in range(1, expected_total + 1) if i not in raw_idx]

    n = len(records)
    exts = Counter(Path(r["image"]).suffix.lower() for r in records)
    orientations = Counter(
        "portrait" if r["height"] > r["width"] * 1.05 else ("landscape" if r["width"] > r["height"] * 1.05 else "square")
        for r in records
    )
    widths = [r["width"] for r in records] or [0]
    heights = [r["height"] for r in records] or [0]
    min_side = min(min(r["width"], r["height"]) for r in records) if records else 0
    max_side = max(max(r["width"], r["height"]) for r in records) if records else 0

    # dataset.toml (paths relative to project root; run training from project root)
    toml = f"""[general]
enable_bucket = true
min_bucket_reso = {MIN_BUCKET}
max_bucket_reso = {MAX_BUCKET}
bucket_reso_steps = 64
bucket_no_upscale = false
caption_extension = ".txt"

[[datasets]]
resolution = {RESOLUTION}
batch_size = {args.batch_size}

[[datasets.subsets]]
image_dir = "data/01_dataset"
num_repeats = 1
shuffle_caption = false
keep_tokens = 1
caption_extension = ".txt"
"""
    (TRAIN_DIR / "dataset.toml").write_text(toml, encoding="utf-8")

    stats = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "trigger": TRIGGER,
        "source": str(src),
        "dataset_dir": str(dst),
        "expected_total": expected_total,
        "raw_files": len(raw_files),
        "dataset_images": n,
        "extensions": dict(exts),
        "orientations": dict(orientations),
        "width_range": [min(widths), max(widths)],
        "height_range": [min(heights), max(heights)],
        "min_side": min_side,
        "max_side": max_side,
        "duplicates": duplicates,
        "skipped": skipped,
        "missing_indices": missing_indices,
        "records": records,
    }
    (dst / "_dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    steps = n * args.epochs // max(1, args.batch_size)
    summary = [
        f"trigger: {TRIGGER}",
        f"dataset images: {n} / expected {expected_total or '?'} (raw files {len(raw_files)})",
        f"extensions: {dict(exts)}",
        f"orientations: {dict(orientations)}",
        f"resolution range: {min(widths)}–{max(widths)} x {min(heights)}–{max(heights)}; min side {min_side}px; max side {max_side}px",
        f"exact duplicates skipped: {len(duplicates)}; skipped: {len(skipped)}; missing raw indices: {len(missing_indices)}",
        f"training config: resolution {RESOLUTION}, batch {args.batch_size}, epochs {args.epochs}, subset repeats 1 -> {steps} optimizer steps",
        f"dataset.toml: {TRAIN_DIR / 'dataset.toml'}",
        f"image_dir: data/01_dataset (relative to project root {ROOT})",
        "captions: run `python scripts/tag_wd14.py` then check _tag_report.csv; each image needs a same-stem .txt ending with trigger if absent",
        "caption_dropout: disabled (0) to stay compatible with --cache_text_encoder_outputs",
    ]
    (TRAIN_DIR / "_dataset_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary), flush=True)
    if duplicates:
        print(f"[prepare] duplicates (first 10): {duplicates[:10]}", flush=True)
    if skipped:
        print(f"[prepare] skipped (first 10): {skipped[:10]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())