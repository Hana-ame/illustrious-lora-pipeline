#!/usr/bin/env python3
"""Cartesian-product completeness checker for Anima epoch x LoRA-weight sweeps.

Expected grid:
  epoch_00_baseline/                 x eval_prompts seeds
  epoch_01..N/weights/w_<weight>/    x eval_weight_prompts seeds (for every weight)
  epoch_01..N/full_w_<ref>/          x eval_prompts seeds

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
    # Deduplicate while preserving sorted numeric order.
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
                f"duplicate seed {s['seed']} in {path} (P{by_seed[s['seed']]['line']} and line {s['line']})"
            )
        else:
            by_seed[s["seed"]] = s
    return specs, errors


def seed_from_filename(name: str):
    m = re.search(r"_(\d+)(?:_[^_]*)?\.(?:png|jpe?g|webp)$", name, re.IGNORECASE)
    return int(m.group(1)) if m else None


def norm(w):
    return f"{w:.2f}"


def scan_cell(path: Path, expected_seeds, epoch, kind, weight):
    """Scan one expected directory; return (cells, unexpected_dirs, missing_dir)."""
    cells = []
    if not path.is_dir():
        for seed in expected_seeds:
            cells.append({
                "epoch": epoch, "kind": kind, "weight": weight,
                "seed": seed, "status": "missing", "files": [],
                "note": "directory missing",
            })
        return cells, [], str(path)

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
            found.setdefault(seed, []).append(p.name)

    for seed in expected_seeds:
        names = found.pop(seed, [])
        if not names:
            status = "missing"
        elif len(names) == 1:
            status = "ok"
        else:
            status = "duplicate"
        cells.append({
            "epoch": epoch, "kind": kind, "weight": weight,
            "seed": seed, "status": status, "files": names,
        })

    for seed, names in sorted(found.items()):
        for name in names:
            cells.append({
                "epoch": epoch, "kind": kind, "weight": weight,
                "seed": seed, "status": "unexpected", "files": [name],
            })
    for name in unparsed:
        cells.append({
            "epoch": epoch, "kind": kind, "weight": weight,
            "seed": None, "status": "unparsed", "files": [name],
        })
    return cells, [], None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("samples_root", nargs="?", default=str(PROJECT_ROOT / "outputs/samples"))
    ap.add_argument("--prompts", default=str(PROJECT_ROOT / "configs/eval_prompts.txt"),
                    help="full-prompt table used by baseline and full_w_* reference")
    ap.add_argument("--sweep-prompts", default=str(PROJECT_ROOT / "configs/eval_weight_prompts.txt"),
                    help="prompt subset used by weights/w_* sweep")
    ap.add_argument("--weights", default=None,
                    help="space/comma separated weights; default env WEIGHT_SWEEP or 0.2..1.2")
    ap.add_argument("--epochs", type=int, default=None,
                    help="number of trained epochs to expect; default env EPOCHS/MAX_TRAIN_EPOCHS or 5")
    ap.add_argument("--reference-weight", type=float, default=None,
                    help="full reference weight dir full_w_<w>; default env REFERENCE_LORA_MULTIPLIER or 1.0")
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
        os.environ.get("EPOCHS") or os.environ.get("MAX_TRAIN_EPOCHS") or "5"
    )
    ref_raw = args.reference_weight if args.reference_weight is not None else (
        os.environ.get("REFERENCE_LORA_MULTIPLIER") or "1.0"
    )
    try:
        weights = parse_weights(weights_raw)
        epochs = int(epochs_raw)
        ref_weight = float(ref_raw)
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
    except ValueError as e:
        print(f"[cartesian] invalid config: {e}", file=sys.stderr)
        return 2

    prompts_path = Path(args.prompts).resolve()
    sweep_path = Path(args.sweep_prompts).resolve()
    try:
        full_specs, full_errs = parse_prompt_file(prompts_path)
        sweep_specs, sweep_errs = parse_prompt_file(sweep_path)
    except (OSError, ValueError) as e:
        print(f"[cartesian] prompt table error: {e}", file=sys.stderr)
        return 2

    config_errors = full_errs + sweep_errs
    full_by_seed = {s["seed"]: s for s in full_specs}
    for s in sweep_specs:
        f = full_by_seed.get(s["seed"])
        if f is None:
            config_errors.append(
                f"sweep prompt {s['label']} seed {s['seed']} is missing from full prompt table (no baseline match)"
            )
            continue
        for key in ("prompt", "width", "height"):
            if s[key] != f[key]:
                config_errors.append(
                    f"sweep prompt {s['label']} seed {s['seed']} {key} differs from full prompt table"
                )

    full_seeds = [s["seed"] for s in full_specs]
    sweep_seeds = [s["seed"] for s in sweep_specs]

    cells = []
    unexpected_dirs = []
    missing_dirs = []
    ref_label = norm(ref_weight)
    expected_dirs_under_root = set()

    if not args.skip_baseline:
        base_dir = root / "epoch_00_baseline"
        expected_dirs_under_root.add(base_dir.name)
        got, ud, md = scan_cell(base_dir, full_seeds, 0, "baseline", None)
        cells.extend(got)
        unexpected_dirs.extend(ud)
        if md:
            missing_dirs.append(md)

    for e in range(1, epochs + 1):
        epoch_name = f"epoch_{e:02d}"
        expected_dirs_under_root.add(epoch_name)
        epoch_dir = root / epoch_name

        for w in weights:
            w_label = norm(w)
            wdir = epoch_dir / "weights" / f"w_{w_label}"
            got, ud, md = scan_cell(wdir, sweep_seeds, e, "weight_sweep", w_label)
            cells.extend(got)
            unexpected_dirs.extend(ud)
            if md:
                missing_dirs.append(md)

        full_dir = epoch_dir / f"full_w_{ref_label}"
        got, ud, md = scan_cell(full_dir, full_seeds, e, "full_ref", ref_label)
        cells.extend(got)
        unexpected_dirs.extend(ud)
        if md:
            missing_dirs.append(md)

        # Extra weight dirs / full_w_* dirs not in the expected product.
        wroot = epoch_dir / "weights"
        if wroot.is_dir():
            for d in sorted(wroot.iterdir()):
                if d.is_dir() and d.name.startswith("w_") and d.name not in {f"w_{norm(w)}" for w in weights}:
                    unexpected_dirs.append(str(d))
        if epoch_dir.is_dir():
            for d in sorted(epoch_dir.iterdir()):
                if d.is_dir() and d.name.startswith("full_w_") and d.name != f"full_w_{ref_label}":
                    unexpected_dirs.append(str(d))

    # Extra epoch_* directories beyond the expected range.
    allowed_epoch_names = set(expected_dirs_under_root) | {"epoch_00_baseline"}
    for d in sorted(root.iterdir()):
        if d.is_dir() and d.name.startswith("epoch_") and d.name not in allowed_epoch_names:
            unexpected_dirs.append(str(d))

    expected_count = (0 if args.skip_baseline else len(full_seeds)) + epochs * (
        len(weights) * len(sweep_seeds) + len(full_seeds)
    )
    summary = {
        "expected_cells": expected_count,
        "ok": sum(1 for c in cells if c["status"] == "ok"),
        "missing": sum(1 for c in cells if c["status"] == "missing"),
        "duplicate": sum(1 for c in cells if c["status"] == "duplicate"),
        "unexpected": sum(1 for c in cells if c["status"] == "unexpected"),
        "unparsed": sum(1 for c in cells if c["status"] == "unparsed"),
        "unexpected_dirs": len(unexpected_dirs),
        "missing_dirs": len(missing_dirs),
    }
    passed = (
        not config_errors
        and summary["missing"] == 0
        and summary["duplicate"] == 0
        and summary["unexpected"] == 0
        and summary["unparsed"] == 0
        and summary["unexpected_dirs"] == 0
        and summary["ok"] == summary["expected_cells"]
    )

    report = {
        "root": str(root),
        "config": {
            "prompts": str(prompts_path),
            "sweep_prompts": str(sweep_path),
            "weights": [norm(w) for w in weights],
            "epochs": epochs,
            "reference_weight": ref_label,
            "skip_baseline": args.skip_baseline,
            "full_prompt_count": len(full_specs),
            "sweep_prompt_count": len(sweep_specs),
            "full_seeds": full_seeds,
            "sweep_seeds": sweep_seeds,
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
    print(f"prompts: full={len(full_specs)} sweep={len(sweep_specs)}; weights={[norm(w) for w in weights]}; epochs=1..{epochs}; full_ref=full_w_{ref_label}")
    print(
        f"cells: expected={summary['expected_cells']} ok={summary['ok']} missing={summary['missing']} "
        f"duplicate={summary['duplicate']} unexpected={summary['unexpected']} unparsed={summary['unparsed']} "
        f"unexpected_dirs={summary['unexpected_dirs']} missing_dirs={summary['missing_dirs']}"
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