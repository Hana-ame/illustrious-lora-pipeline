#!/usr/bin/env python3
"""Inspect Anima training artifacts for resume decisions.

Commands:
  checkpoint <file.safetensors> [--epoch N]
      Validate the safetensors header/tensor extents and read metadata.ss_epoch.
      With --epoch N, exit 0 only if ss_epoch == N.
  state <state_dir>
      Read current_epoch from <state_dir>/train_state.json and check the dir
      contains accelerator state files. Prints just the integer epoch on success.

Exit codes: 0 ok, 1 invalid/not matching, 2 usage/IO error.
"""
import argparse
import json
import struct
import sys
from pathlib import Path


def read_safetensors_metadata(path: Path):
    size = path.stat().st_size
    if size < 8:
        raise ValueError("file smaller than 8-byte header length")
    with path.open("rb") as f:
        raw_len = f.read(8)
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > 64 * 1024 * 1024 or header_len > size - 8:
            raise ValueError(f"invalid header length {header_len} (file size {size})")
        header_raw = f.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError("truncated header")
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"invalid header JSON: {e}")
    if not isinstance(header, dict):
        raise ValueError("header is not a JSON object")

    data_len = size - 8 - header_len
    tensors = 0
    for key, info in header.items():
        if key == "__metadata__":
            continue
        tensors += 1
        if not isinstance(info, dict):
            raise ValueError(f"bad tensor entry {key!r}")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(v, int) for v in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > data_len
        ):
            raise ValueError(f"tensor {key!r} has invalid/truncated data_offsets={offsets!r} (data_len={data_len})")
    if tensors == 0:
        raise ValueError("no tensors in header")
    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return metadata


def cmd_checkpoint(args):
    path = Path(args.file)
    if not path.is_file():
        print(f"[artifact] missing checkpoint: {path}", file=sys.stderr)
        return 1
    try:
        metadata = read_safetensors_metadata(path)
    except (OSError, ValueError) as e:
        print(f"[artifact] invalid checkpoint {path}: {e}", file=sys.stderr)
        return 1
    epoch_raw = metadata.get("ss_epoch")
    try:
        epoch = int(epoch_raw) if epoch_raw is not None else None
    except (TypeError, ValueError):
        epoch = None
    if args.epoch is not None:
        if epoch is None:
            print(f"[artifact] {path}: metadata.ss_epoch missing/unparseable", file=sys.stderr)
            return 1
        if epoch != args.epoch:
            print(f"[artifact] {path}: epoch mismatch (metadata ss_epoch={epoch}, expected {args.epoch})", file=sys.stderr)
            return 1
    print(f"epoch={epoch if epoch is not None else 'unknown'}")
    return 0


def cmd_state(args):
    d = Path(args.state_dir)
    if not d.is_dir():
        print(f"[artifact] missing state dir: {d}", file=sys.stderr)
        return 1
    state_file = d / "train_state.json"
    if not state_file.is_file():
        print(f"[artifact] missing train_state.json in {d}", file=sys.stderr)
        return 1
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"[artifact] invalid train_state.json in {d}: {e}", file=sys.stderr)
        return 1
    epoch = data.get("current_epoch") if isinstance(data, dict) else None
    if not isinstance(epoch, int):
        print(f"[artifact] train_state.json in {d} has no integer current_epoch", file=sys.stderr)
        return 1
    others = [p for p in d.iterdir() if p.name != "train_state.json"]
    if not others:
        print(f"[artifact] state dir {d} has no accelerator state files", file=sys.stderr)
        return 1
    print(epoch)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    cp = sub.add_parser("checkpoint")
    cp.add_argument("file")
    cp.add_argument("--epoch", type=int, default=None)
    cp.set_defaults(func=cmd_checkpoint)

    st = sub.add_parser("state")
    st.add_argument("state_dir")
    st.set_defaults(func=cmd_state)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())