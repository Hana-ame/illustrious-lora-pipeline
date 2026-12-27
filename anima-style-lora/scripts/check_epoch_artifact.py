#!/usr/bin/env python3
"""Inspect Anima training artifacts for resume decisions.

Commands:
  checkpoint <file.safetensors> [--epoch N]
      Validate the safetensors header/tensor extents and read metadata.ss_epoch.
      With --epoch N, exit 0 only if ss_epoch == N.
  state <state_dir>
      Validate an accelerate/sd-scripts save_state directory:
        - train_state.json with integer current_epoch / current_step
        - model.safetensors (or pytorch_model.bin) with valid weights
        - optimizer.bin, scheduler.bin, random_states_0.pkl (non-empty, valid torch container)
      Prints just the integer current_epoch on success.

Exit codes: 0 ok, 1 invalid/not matching, 2 usage/IO error.
"""
import argparse
import json
import struct
import sys
import zipfile
from pathlib import Path

# safetensors dtype -> bytes per element (standard safetensors spec).
DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _is_int(v):
    # bool is a subclass of int in Python; reject it explicitly.
    return type(v) is int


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
    intervals = []
    tensors = 0
    for key, info in header.items():
        if key == "__metadata__":
            continue
        tensors += 1
        if not isinstance(info, dict):
            raise ValueError(f"bad tensor entry {key!r}")
        dtype = info.get("dtype")
        shape = info.get("shape")
        if dtype not in DTYPE_BYTES:
            raise ValueError(f"tensor {key!r} has unsupported/invalid dtype={dtype!r}")
        if not isinstance(shape, list) or not all(_is_int(v) and v >= 0 for v in shape):
            raise ValueError(f"tensor {key!r} has invalid shape={shape!r}")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(_is_int(v) for v in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > data_len
        ):
            raise ValueError(f"tensor {key!r} has invalid/truncated data_offsets={offsets!r} (data_len={data_len})")
        n_elem = 1
        for dim in shape:
            n_elem *= dim
        expected = n_elem * DTYPE_BYTES[dtype]
        actual = offsets[1] - offsets[0]
        if actual != expected:
            raise ValueError(f"tensor {key!r} byte size mismatch: offsets span {actual}, shape/dtype expect {expected}")
        intervals.append((offsets[0], offsets[1]))

    if tensors == 0:
        raise ValueError("no tensors in header")

    # safetensors data section is tightly packed: starts at 0, contiguous, ends at data_len.
    intervals.sort()
    pos = 0
    for start, end in intervals:
        if start != pos:
            raise ValueError(f"non-contiguous data_offsets (expected start {pos}, got {start})")
        pos = end
    if pos != data_len:
        raise ValueError(f"data section size mismatch: header describes {pos} bytes, file has {data_len}")

    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return metadata


def validate_torch_state_file(path: Path, label: str):
    """Validate a file written by torch.save without importing torch.

    Modern torch.save writes a zip archive (starts with PK\\x03\\x04). Old torch.save
    or pickle files start with pickle protocol marker 0x80. Truncated zips fail
    ZipFile opening because the central directory at EOF is missing.
    """
    if not path.is_file():
        raise ValueError(f"missing {label}: {path.name}")
    size = path.stat().st_size
    if size < 16:
        raise ValueError(f"{label} is empty/truncated ({path.name}, {size} bytes)")
    with path.open("rb") as f:
        sig = f.read(4)
    if sig[:2] == b"PK":
        try:
            with zipfile.ZipFile(path) as zf:
                infos = zf.infolist()
                if not infos:
                    raise ValueError(f"{label} zip archive has no members ({path.name})")
        except zipfile.BadZipFile as e:
            raise ValueError(f"{label} is a truncated/corrupt zip ({path.name}): {e}")
    elif sig[:1] == b"\x80":
        # Legacy pickle-protocol file; can't cheaply verify payload here, but
        # reject empty/truncated-to-nothing files.
        if size < 16:
            raise ValueError(f"{label} is too small to be a pickle ({path.name})")
    else:
        raise ValueError(f"{label} is not a valid torch/pickle file header ({path.name}: {sig!r})")


def validate_state_dir(d: Path) -> int:
    if not d.is_dir():
        raise ValueError(f"missing state dir: {d}")
    state_file = d / "train_state.json"
    if not state_file.is_file():
        raise ValueError(f"missing train_state.json in {d}")
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"invalid train_state.json in {d}: {e}")
    if not isinstance(data, dict):
        raise ValueError(f"train_state.json in {d} is not a JSON object")
    epoch = data.get("current_epoch")
    if not _is_int(epoch) or epoch < 0:
        raise ValueError(f"train_state.json in {d} has no non-negative integer current_epoch")
    step = data.get("current_step")
    if step is not None and (not _is_int(step) or step < 0):
        raise ValueError(f"train_state.json in {d} has invalid current_step={step!r}")

    # Model weights: accelerate writes model.safetensors (safe serialization) or pytorch_model.bin.
    safe_model = d / "model.safetensors"
    legacy_model = d / "pytorch_model.bin"
    if safe_model.is_file():
        read_safetensors_metadata(safe_model)
    elif legacy_model.is_file():
        validate_torch_state_file(legacy_model, "model weights")
    else:
        raise ValueError(f"state dir {d} has no model.safetensors or pytorch_model.bin")

    # accelerate save_state writes optimizer.bin, scheduler.bin, random_states_<process>.pkl.
    validate_torch_state_file(d / "optimizer.bin", "optimizer state")
    validate_torch_state_file(d / "scheduler.bin", "scheduler state")
    validate_torch_state_file(d / "random_states_0.pkl", "RNG state")
    return epoch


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
        epoch = int(epoch_raw) if epoch_raw is not None and not isinstance(epoch_raw, bool) else None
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
    try:
        epoch = validate_state_dir(Path(args.state_dir))
    except (OSError, ValueError) as e:
        print(f"[artifact] invalid state {args.state_dir}: {e}", file=sys.stderr)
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