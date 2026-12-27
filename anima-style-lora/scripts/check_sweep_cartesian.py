#!/usr/bin/env python3
"""Cartesian-product completeness checker for Anima epoch x LoRA-weight sweeps.

Expected grid (true Cartesian product):
  epoch_00_baseline/              x all eval_prompts.txt prompt/seed lines (no LoRA)
  epoch_01..N/weights/w_<weight>/ x all eval_prompts.txt prompt/seed lines, for EVERY weight

One cell = (epoch, weight, prompt/seed line); each cell must have exactly one image.
Each cell is matched by the seed embedded in the output filename
(<timeflag>_<seed>.png, as written by anima_minimal_inference.py).
Exit code: 0 = complete; 1 = missing/duplicate/unexpected/unparsed issues; 2 = config/path error.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:  # pragma: no cover - Pillow is required on the training/inference machine
    Image = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp")
DEFAULT_WEIGHTS = "0.2 0.4 0.6 0.8 1.0 1.2"


def parse_weights(raw):
    vals = []
    for tok in raw.replace(",", " ").split():
        try:
            vals.append(float(tok))
        except ValueError:
            raise ValueError(f"invalid weight: {tok!r}")
    if not vals:
        raise ValueError("weight list is empty")
    seen = {}
    for v in vals:
        seen.setdefault(round(v, 6), v)
    return [seen[k] for k in sorted(seen)]


def parse_prompt_file(path: Path):
    """Return (specs, errors). specs have label, seed, width, height, prompt."""
    specs = []
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    for lineno, raw in enumerate(raw_lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        prompt = line.split(" --", 1)[0].strip()
        seed = None
        width = 832
        height = 1216
        for part in line.split(" --")[1:]:
            kv = part.split(" ", 1)
            key = kv[0].strip()
            val = kv[1].strip() if len(kv) > 1 else ""
            try:
                if key == "d":
                    seed = int(val)
                elif key == "w":
                    width = int(val)
                elif key == "h":
                    height = int(val)
            except ValueError:
                raise ValueError(f"{path}:{lineno}: invalid --{key} value {val!r}")
        if seed is None:
            raise ValueError(f"{path}:{lineno}: missing --d SEED")
        specs.append({
            "label": f"P{len(specs) + 1}",
            "line": lineno,
            "seed": seed,
            "width": width,
            "height": height,
            "prompt": prompt,
        })
    if not specs:
        raise ValueError(f"{path}: no prompt lines found")

    errors = []
    by_seed = {}
    for s in specs:
        if s["seed"] in by_seed:
            errors.append(
                f"duplicate seed {s['seed']} in {path} ({by_seed[s['seed']]['label']} and line {s['line']})"
            )
        else:
            by_seed[s["seed"]] = s
    return specs, errors


def seed_from_filename(name: str):
    m = re.search(r"_(\d+)(?:_[^_]*)?\.(?:png|jpe?g|webp)$", name, re.IGNORECASE)
    return int(m.group(1)) if m else None


def norm(w):
    return f"{w:.2f}"


def image_file_error(path: Path, spec=None):
    """Return None if image is a readable full image matching spec size, else error string."""
    if Image is None:
        return "Pillow is not installed; cannot validate generated images"
    try:
        if path.stat().st_size <= 0:
            return "empty file (0 bytes)"
        # verify() checks container/CRC; reopen + load() decodes pixel data to catch truncation.
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            if spec is not None:
                want = (spec["width"], spec["height"])
                if im.size != want:
                    return f"image size {im.size[0]}x{im.size[1]} != expected {want[0]}x{want[1]}"
    except Exception as e:  # Pillow raises many exception types for corrupt/truncated images
        return f"unreadable/truncated image: {e}"
    return None


def scan_cell(path: Path, specs, epoch, kind, weight):
    """Scan one expected directory; return (cells, missing_dir)."""
    cells = []
    expected_seeds = [s["seed"] for s in specs]
    spec_by_seed = {s["seed"]: s for s in specs}
    if not path.is_dir():
        for seed in expected_seeds:
            cells.append({
                "epoch": epoch, "kind": kind, "weight": weight,
                "seed": seed, "status": "missing", "files": [],
                "note": "directory missing",
            })
        return cells, str(path)

    files = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    found = {}
    unparsed = []
    for p in files:
        seed = seed_from_filename(p.name)
        if seed is None:
            unparsed.append(p.name)
        else:
            found.setdefault(seed, []).append((p, p.name))

    for seed in expected_seeds:
        entries = found.pop(seed, [])
        names = [name for _, name in entries]
        note = ""
        if not names:
            status = "missing"
        elif len(names) > 1:
            status = "duplicate"
        else:
            err = image_file_error(entries[0][0], spec_by_seed[seed])
            if err:
                status = "corrupt"
                note = err
            else:
                status = "ok"
        cell = {
            "epoch": epoch, "kind": kind, "weight": weight,
            "seed": seed, "status": status, "files": names,
        }
        if note:
            cell["note"] = note
        cells.append(cell)

    for seed, entries in sorted(found.items()):
        for _, name in entries:
            cells.append({
                "epoch": epoch, "kind": kind, "weight": weight,
                "seed": seed, "status": "unexpected", "files": [name],
            })
    for name in unparsed:
        cells.append({
            "epoch": epoch, "kind": kind, "weight": weight,
            "seed": None, "status": "unparsed", "files": [name],
        })
    return cells, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("samples_root", nargs="?", default=str(PROJECT_ROOT / "outputs/samples"))
    ap.add_argument("--prompts", default=str(PROJECT_ROOT / "configs/eval_prompts.txt"),
                    help="full Cartesian prompt table used for baseline and every weight")
    ap.add_argument("--weights", default=None,
                    help="space/comma separated weights; default env WEIGHT_SWEEP or 0.2..1.2")
    ap.add_argument("--epochs", type=int, default=None,
                    help="number of trained epochs to expect; default env EPOCHS/MAX_TRAIN_EPOCHS or 10")
    ap.add_argument("--skip-baseline", action="store_true", help="do not require epoch_00_baseline")
    ap.add_argument("--json", dest="json_path", default=None,
                    help="report path; default <samples_root>/cartesian_report.json; '-' = no file")
    args = ap.parse_args()

    root = Path(args.samples_root).resolve()
    if not root.is_dir():
        print(f"[cartesian] samples root not found: {root}", file=sys.stderr)
        return 2

    weights_raw = args.weights or os.environ.get("WEIGHT_SWEEP") or DEFAULT_WEIGHTS
    epochs_raw = args.epochs if args.epochs is not None else (
        os.environ.get("EPOCHS") or os.environ.get("MAX_TRAIN_EPOCHS") or "10"
    )
    try:
        weights = parse_weights(weights_raw)
        epochs = int(epochs_raw)
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
    except ValueError as e:
        print(f"[cartesian] invalid config: {e}", file=sys.stderr)
        return 2

    prompts_path = Path(args.prompts).resolve()
    try:
        full_specs, config_errors = parse_prompt_file(prompts_path)
    except (OSError, ValueError) as e:
        print(f"[cartesian] prompt table error: {e}", file=sys.stderr)
        return 2

    full_seeds = [s["seed"] for s in full_specs]

    cells = []
    unexpected_dirs = []
    missing_dirs = []
    expected_dirs_under_root = set()

    if not args.skip_baseline:
        base_dir = root / "epoch_00_baseline"
        expected_dirs_under_root.add(base_dir.name)
        got, md = scan_cell(base_dir, full_specs, 0, "baseline", None)
        cells.extend(got)
        if md:
            missing_dirs.append(md)

    for e in range(1, epochs + 1):
        epoch_name = f"epoch_{e:02d}"
        expected_dirs_under_root.add(epoch_name)
        epoch_dir = root / epoch_name

        wroot = epoch_dir / "weights"
        expected_weight_names = {f"w_{norm(w)}" for w in weights}
        for w in weights:
            w_label = norm(w)
            wdir = wroot / f"w_{w_label}"
            got, md = scan_cell(wdir, full_specs, e, "full_grid", w_label)
            cells.extend(got)
            if md:
                missing_dirs.append(md)

        # Extra weight dirs / extra dirs under epoch_XX are outside the expected product.
        if wroot.is_dir():
            for d in sorted(wroot.iterdir()):
                if d.is_dir() and d.name not in expected_weight_names:
                    unexpected_dirs.append(str(d))
        if epoch_dir.is_dir():
            for d in sorted(epoch_dir.iterdir()):
                if d.is_dir() and d.name != "weights":
                    unexpected_dirs.append(str(d))

    # Extra epoch_* directories beyond the expected range.
    allowed_epoch_names = set(expected_dirs_under_root) | {"epoch_00_baseline"}
    for d in sorted(root.iterdir()):
        if d.is_dir() and d.name.startswith("epoch_") and d.name not in allowed_epoch_names:
            unexpected_dirs.append(str(d))

    expected_count = (0 if args.skip_baseline else len(full_seeds)) + epochs * (
        len(weights) * len(full_seeds)
    )
    summary = {
        "expected_cells": expected_count,
        "ok": sum(1 for c in cells if c["status"] == "ok"),
        "missing": sum(1 for c in cells if c["status"] == "missing"),
        "duplicate": sum(1 for c in cells if c["status"] == "duplicate"),
        "unexpected": sum(1 for c in cells if c["status"] == "unexpected"),
        "unparsed": sum(1 for c in cells if c["status"] == "unparsed"),
        "corrupt": sum(1 for c in cells if c["status"] == "corrupt"),
        "unexpected_dirs": len(unexpected_dirs),
        "missing_dirs": len(missing_dirs),
    }
    passed = (
        not config_errors
        and summary["missing"] == 0
        and summary["duplicate"] == 0
        and summary["unexpected"] == 0
        and summary["unparsed"] == 0
        and summary["corrupt"] == 0
        and summary["unexpected_dirs"] == 0
        and summary["ok"] == summary["expected_cells"]
    )

    report = {
        "root": str(root),
        "config": {
            "prompts": str(prompts_path),
            "weights": [norm(w) for w in weights],
            "epochs": epochs,
            "skip_baseline": args.skip_baseline,
            "prompt_count": len(full_specs),
            "seeds": full_seeds,
        },
        "config_errors": config_errors,
        "summary": summary,
        "passed": passed,
        "unexpected_dirs": unexpected_dirs,
        "missing_dirs": missing_dirs,
        "cells": cells,
    }

    json_path = args.json_path
    if json_path is None:
        json_path = str(root / "cartesian_report.json")
    if json_path != "-":
        out = Path(json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Human summary.
    print("=== Cartesian sweep check ===")
    print(f"root: {root}")
    print(
        f"prompts={len(full_specs)} seeds={full_seeds}; weights={[norm(w) for w in weights]}; "
        f"epochs=1..{epochs}; grid=epoch x weight x prompt/seed"
    )
    print(
        f"cells: expected={summary['expected_cells']} ok={summary['ok']} missing={summary['missing']} "
        f"duplicate={summary['duplicate']} unexpected={summary['unexpected']} unparsed={summary['unparsed']} "
        f"corrupt={summary['corrupt']} unexpected_dirs={summary['unexpected_dirs']} missing_dirs={summary['missing_dirs']}"
    )
    if config_errors:
        print("config errors:")
        for err in config_errors:
            print(f"  - {err}")
    if not passed:
        shown = 0
        for c in cells:
            if c["status"] != "ok":
                if shown >= 30:
                    print("  ... (more issues in JSON report)")
                    break
                print(f"  [{c['status']}] epoch={c['epoch']:02d} kind={c['kind']} weight={c['weight']} seed={c['seed']} files={c['files']}")
                if c.get("note"):
                    print(f"    note: {c['note']}")
                shown += 1
        for d in unexpected_dirs[:10]:
            print(f"  [unexpected_dir] {d}")
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    if json_path != "-":
        print(f"report: {json_path}")
    if config_errors:
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())