#!/usr/bin/env python3
"""WD14 (EVA02-Large v3) auto-tagger for the Anima style LoRA dataset.

Reads   data/01_dataset/tsukiyo_*.{png,jpg,jpeg,webp}
Writes  data/01_dataset/<same-stem>.txt
        data/01_dataset/_tag_report.csv, _tag_freq.txt

Caption format: "<trigger>, tag, tag, ..." (general Danbooru tags only; character
and rating tags are dropped so the LoRA learns Tsukiyo's style rather than a cast).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "01_dataset"
WD14_DIR = ROOT / "models" / "wd14"
TRIGGER = "tsukiyo_style"
EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def load_tags(csv_path: Path):
    names, cats = [], []
    with csv_path.open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            names.append(row["name"])
            cats.append(int(row["category"]))
    return names, cats


def prepare(img: Image.Image, target: int) -> np.ndarray:
    """Match SmilingWolf/wd-tagger app.py: white-composite RGBA, pad square, BICUBIC, RGB->BGR, 0-255 float32."""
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
    arr = np.asarray(padded, dtype=np.float32)[:, :, ::-1]
    return np.expand_dims(arr, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DATASET))
    ap.add_argument("--threshold", type=float, default=0.35)
    ap.add_argument("--max-tags", type=int, default=40)
    ap.add_argument("--trigger", default=TRIGGER)
    ap.add_argument("--prefix", default="tsukiyo_", help="only tag images whose filename starts with this prefix")
    ap.add_argument("--overwrite", action="store_true", default=True)
    ap.add_argument("--no-spaces", action="store_true", help="keep Danbooru underscores instead of spaces")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N images")
    ap.add_argument("--shard-index", type=int, default=0, help="optional parallel shard index 0..N-1")
    ap.add_argument("--shard-count", type=int, default=1, help="optional number of parallel shards")
    ap.add_argument("--threads", type=int, default=0, help="onnxruntime intra-op threads (0 = auto min(8, cpu))")
    ap.add_argument("--skip-existing", action="store_true", help="reuse existing captions (still included in report/freq)")
    args = ap.parse_args()

    d = Path(args.dir)
    model_path = WD14_DIR / "model.onnx"
    tags_csv = WD14_DIR / "selected_tags.csv"
    if not model_path.is_file() or not tags_csv.is_file():
        print(f"[tag] missing WD14 files: {model_path} / {tags_csv}; run scripts/download_wd14.mjs first", flush=True)
        return 1

    try:
        import onnxruntime as ort
    except Exception as e:  # noqa: BLE001
        print(f"[tag] onnxruntime not installed: {e!r}; run `python -m pip install onnxruntime`", flush=True)
        return 1

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = args.threads if args.threads > 0 else max(1, min(8, os.cpu_count() or 4))
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    target = int(sess.get_inputs()[0].shape[1])  # 448
    names, cats = load_tags(tags_csv)
    general_idx = [i for i, c in enumerate(cats) if c == 0]

    files = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in EXTS and p.name.startswith(args.prefix))
    if args.shard_count > 1:
        if not (0 <= args.shard_index < args.shard_count):
            print(f"[tag] invalid shard {args.shard_index}/{args.shard_count}", flush=True)
            return 2
        files = files[args.shard_index::args.shard_count]
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"[tag] no images in {d}", flush=True)
        return 2

    freq = Counter()
    rows = []
    failures = []
    t0 = time.time()
    for n, p in enumerate(files, 1):
        cap_path = p.with_suffix(".txt")
        if args.skip_existing and cap_path.is_file():
            old = cap_path.read_text(encoding="utf-8", errors="replace").strip()
            if old.lower().startswith(args.trigger.lower()):
                tags = [t.strip() for t in old.split(",") if t.strip()][1:]
                freq.update(tags)
                rows.append([p.name, len(tags), ", ".join(tags[:8])])
                if n % 20 == 0 or n == len(files):
                    print(f"[tag] {n}/{len(files)} (reused caption {p.name}, tags={len(tags)})", flush=True)
                continue
        try:
            with Image.open(p) as im:
                im.load()
                x = prepare(im, target)
            probs = sess.run(None, {in_name: x})[0][0].astype(float)
            cand = sorted(((names[i], float(probs[i])) for i in general_idx), key=lambda t: -t[1])
            tags: list[str] = []
            for name, pr in cand:
                if pr < args.threshold:
                    break
                low = name.lower()
                if low == args.trigger.lower():
                    continue
                tag = name if args.no_spaces else name.replace("_", " ")
                if tag.lower() in {x.lower() for x in tags}:
                    continue
                tags.append(tag)
                if len(tags) >= args.max_tags:
                    break
        except Exception as e:  # noqa: BLE001
            failures.append((p.name, repr(e)))
            tags = []
        parts = [args.trigger] + tags
        (p.with_suffix(".txt")).write_text(", ".join(parts) + "\n", encoding="utf-8")
        freq.update(tags)
        rows.append([p.name, len(tags), ", ".join(tags[:8])])
        if n % 20 == 0 or n == len(files):
            dt = time.time() - t0
            print(f"[tag] {n}/{len(files)} ({dt:.0f}s, {dt/max(1,n):.2f}s/img) latest={p.name} tags={len(tags)}", flush=True)

    suffix = f"_part{args.shard_index}" if args.shard_count > 1 else ""
    with (d / f"_tag_report{suffix}.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["file", "n_tags", "top8"])
        w.writerows(rows)
    with (d / f"_tag_freq{suffix}.txt").open("w", encoding="utf-8") as fp:
        fp.write(f"# trigger: {args.trigger}\n")
        fp.write(f"# files: {len(files)}; failures: {len(failures)}\n")
        for t, c in freq.most_common(120):
            fp.write(f"{c}\t{t}\n")
    if failures:
        print(f"[tag] failed {len(failures)} images (trigger-only captions written): {failures[:5]}", flush=True)
    print(f"[tag] done: {len(files)} captions in {d} ({time.time()-t0:.0f}s); top tags: "
          + ", ".join(f"{t}x{c}" for t, c in freq.most_common(8)), flush=True)
    return 0 if len(failures) < len(files) else 3


if __name__ == "__main__":
    sys.exit(main())