#!/usr/bin/env python3
"""Preflight check for the Anima style LoRA project.

Usage:
  python scripts/verify_assets.py                 # full check (models + dataset + captions + WD14 + sd-scripts)
  python scripts/verify_assets.py --dataset-only  # fast check used by train_anima_lora.sh
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIGGER = "tsukiyo_style"
EXPECTED_IMAGES = 435

MODEL_SPECS = [
    ("models/diffusion_models/anima-base-v1.0.safetensors", 4182218328, True, "Anima Base v1.0 DiT"),
    ("models/text_encoders/qwen_3_06b_base.safetensors", 1192135096, True, "Qwen3-0.6B text encoder"),
    ("models/vae/qwen_image_vae.safetensors", 253806246, True, "Qwen-Image VAE"),
    ("models/diffusion_models/WAI-ANIMA1.safetensors", 4182233976, False, "WAI-ANIMA v1.0 test base (optional)"),
    ("models/wd14/model.onnx", 1260435999, False, "WD14 tagger ONNX"),
]
EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-only", action="store_true")
    args = ap.parse_args()

    problems: list[str] = []
    warnings: list[str] = []

    ds = ROOT / "data" / "01_dataset"
    stats = {}
    stats_path = ds / "_dataset_stats.json"
    if stats_path.is_file():
        import json
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    expected_images = int(stats.get("dataset_images", EXPECTED_IMAGES)) if stats else EXPECTED_IMAGES
    images = sorted(p for p in ds.iterdir() if p.is_file() and p.suffix.lower() in EXTS and p.name.startswith("tsukiyo_")) if ds.is_dir() else []
    captions = [p for p in images if p.with_suffix(".txt").is_file()]
    bad_caption = []
    for p in captions:
        txt = p.with_suffix(".txt").read_text(encoding="utf-8", errors="replace").strip()
        if not txt.lower().startswith(TRIGGER.lower()):
            bad_caption.append(p.name)
    print(f"[verify] dataset images: {len(images)} (expected {expected_images})")
    print(f"[verify] captions: {len(captions)}/{len(images)}" + (f"; not starting with {TRIGGER}: {bad_caption[:5]}" if bad_caption else ""))
    if len(images) != expected_images:
        problems.append(f"dataset has {len(images)}/{expected_images} images")
    if stats:
        if stats.get("raw_files") != EXPECTED_IMAGES:
            problems.append(f"dataset stats say raw_files={stats.get('raw_files')} != {EXPECTED_IMAGES}")
        if stats.get("missing_indices"):
            problems.append(f"dataset stats report {len(stats['missing_indices'])} missing gallery indices")
    else:
        problems.append("missing data/01_dataset/_dataset_stats.json (run scripts/prepare_dataset.py)")
    if len(captions) != len(images):
        missing = [p.name for p in images if not p.with_suffix('.txt').is_file()]
        problems.append(f"{len(images)-len(captions)} images missing .txt captions (e.g. {missing[:3]})")
    if bad_caption:
        problems.append(f"{len(bad_caption)} captions do not start with trigger {TRIGGER}")
    toml = ROOT / "data" / "training" / "dataset.toml"
    if not toml.is_file():
        problems.append("missing data/training/dataset.toml")
    else:
        text = toml.read_text(encoding="utf-8")
        m = re.search(r'image_dir\s*=\s*"([^"]+)"', text)
        if not m or not (ROOT / m.group(1)).is_dir():
            problems.append("dataset.toml image_dir missing or not found from project root")
        if "resolution" not in text or "batch_size" not in text:
            problems.append("dataset.toml missing resolution/batch_size")
        cfg = None
        try:
            import tomllib
            cfg = tomllib.loads(text)
        except Exception:
            try:
                import toml
                cfg = toml.loads(text)
            except Exception as e:  # noqa: BLE001
                problems.append(f"dataset.toml cannot be parsed as TOML: {e!r}")
        if isinstance(cfg, dict):
            datasets = cfg.get("datasets", [])
            if not isinstance(datasets, list) or not datasets:
                problems.append("dataset.toml has no [[datasets]] entries")
            for i, ds_cfg in enumerate(datasets if isinstance(datasets, list) else []):
                res = ds_cfg.get("resolution") if isinstance(ds_cfg, dict) else None
                res_ok = isinstance(res, int) and not isinstance(res, bool)
                res_ok = res_ok or (
                    isinstance(res, list)
                    and len(res) == 2
                    and all(isinstance(x, int) and not isinstance(x, bool) for x in res)
                )
                if not res_ok:
                    problems.append(
                        f"dataset.toml datasets[{i}].resolution={res!r} invalid; "
                        "sd-scripts requires int or [int, int] (not a string)"
                    )
                subsets = ds_cfg.get("subsets", []) if isinstance(ds_cfg, dict) else []
                for j, sub in enumerate(subsets if isinstance(subsets, list) else []):
                    if not isinstance(sub, dict):
                        continue
                    dropout = sub.get("caption_dropout_rate", 0) or 0
                    try:
                        dropout = float(dropout)
                    except (TypeError, ValueError):
                        dropout = 0.0
                    if dropout > 0:
                        problems.append(
                            f"dataset.toml datasets[{i}].subsets[{j}].caption_dropout_rate={dropout:g} "
                            "conflicts with train_anima_lora.sh --cache_text_encoder_outputs"
                        )

    if not args.dataset_only:
        print("[verify] models:")
        for rel, size, required, label in MODEL_SPECS:
            p = ROOT / rel
            status = "MISSING"
            if p.is_file():
                actual = p.stat().st_size
                if actual != size:
                    status = f"BAD SIZE {actual} != {size}"
                else:
                    status = "OK"
            print(f"  {label:38s} {rel}: {status}")
            if status != "OK":
                (problems if required else warnings).append(f"{rel}: {status}")
        tags = ROOT / "models" / "wd14" / "selected_tags.csv"
        if not tags.is_file() or tags.stat().st_size < 100_000:
            warnings.append("models/wd14/selected_tags.csv missing/too small (only needed for re-tagging)")
        sd = ROOT / "vendor" / "sd-scripts" / "anima_train_network.py"
        if not sd.is_file():
            warnings.append("vendor/sd-scripts/anima_train_network.py missing (run scripts/setup_sd_scripts.sh on the cloud GPU machine)")
        else:
            print(f"[verify] sd-scripts: OK ({sd})")
        if stats:
            if stats.get("duplicates"):
                warnings.append(f"exact duplicate source images skipped: {len(stats['duplicates'])}")
            if stats.get("skipped"):
                warnings.append(f"skipped source images: {len(stats['skipped'])}")
            print(f"[verify] stats: extensions={stats.get('extensions')} orientations={stats.get('orientations')} min_side={stats.get('min_side')}px")

    for w in warnings:
        print(f"[verify] WARN: {w}")
    for p in problems:
        print(f"[verify] FAIL: {p}")
    if problems:
        print(f"[verify] RESULT: NOT READY ({len(problems)} problem(s))")
        return 1
    print("[verify] RESULT: OK" + (" (dataset-only)" if args.dataset_only else " — ready to train"))
    return 0


if __name__ == "__main__":
    sys.exit(main())