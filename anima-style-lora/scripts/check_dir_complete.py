#!/usr/bin/env python3
"""Return 0 iff DIR contains exactly one valid image for every prompt/seed line.

Used by the resume-aware orchestrator:
  - baseline dir complete? skip generation
  - weight dir complete? skip generation; otherwise clean and regenerate
Each expected image must decode with Pillow and match the prompt table's width/height.
Exit codes: 0 complete, 1 incomplete/invalid, 2 config/usage error.
"""
import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
from check_sweep_cartesian import IMG_EXTS, image_file_error, parse_prompt_file, seed_from_filename  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory")
    ap.add_argument("--prompts", default=str(PROJECT_ROOT / "configs/eval_prompts.txt"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    directory = Path(args.directory)
    prompts_path = Path(args.prompts)
    try:
        specs, errors = parse_prompt_file(prompts_path)
    except (OSError, ValueError) as e:
        if not args.quiet:
            print(f"[dir-check] prompt table error: {e}", file=sys.stderr)
        return 2
    if errors:
        if not args.quiet:
            for err in errors:
                print(f"[dir-check] {err}", file=sys.stderr)
        return 2

    spec_by_seed = {s["seed"]: s for s in specs}
    expected = list(spec_by_seed)
    expected_set = set(expected)
    if not directory.is_dir():
        if not args.quiet:
            print(f"[dir-check] INCOMPLETE {directory}: missing directory")
        return 1

    found = {}
    unparsed = []
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            seed = seed_from_filename(p.name)
            if seed is None:
                unparsed.append(p.name)
            else:
                found.setdefault(seed, []).append(p)

    missing = [s for s in expected if s not in found]
    duplicates = {s: [p.name for p in ps] for s, ps in found.items() if len(ps) > 1 and s in expected_set}
    unexpected = sorted(s for s in found if s not in expected_set)
    corrupt = {}
    for seed in expected:
        ps = found.get(seed, [])
        if len(ps) == 1:
            err = image_file_error(ps[0], spec_by_seed[seed])
            if err:
                corrupt[seed] = err
    ok = not missing and not duplicates and not unexpected and not unparsed and not corrupt

    if not args.quiet:
        if ok:
            print(f"[dir-check] OK {directory}: {len(expected)} seeds (all images decoded)")
        else:
            bits = []
            if missing:
                bits.append(f"missing={missing}")
            if duplicates:
                bits.append(f"duplicates={duplicates}")
            if unexpected:
                bits.append(f"unexpected_seeds={unexpected}")
            if unparsed:
                bits.append(f"unparsed={unparsed}")
            if corrupt:
                bits.append(f"corrupt={corrupt}")
            print(f"[dir-check] INCOMPLETE {directory}: " + "; ".join(bits))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())