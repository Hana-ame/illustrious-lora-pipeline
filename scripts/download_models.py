#!/usr/bin/env python3
"""Resilient multi-threaded range downloader for Anima models (hf-mirror, OpenSSL via requests).

Why this exists: on Windows, curl.exe uses schannel and throws SEC_E_DECRYPT_FAILURE on large
ranges from hf-mirror. Python requests uses OpenSSL and works; this script also resumes .part
files from earlier downloaders by detecting already-written non-zero chunks.

Usage: python scripts/download_models.py [--only base,wai] [--concurrency 8] [--chunk-mb 8]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import threading
import time
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
LOG = ROOT / "data" / ".state" / "models_download.log"
MIB = 1024 * 1024
PROXY = "http://127.0.0.1:10809"
HF_IPS = ["104.250.143.18", "104.250.143.19", "104.250.143.20", "104.250.143.21", "104.250.143.22"]
_ip_cycle = itertools.count()
_ip_lock = threading.Lock()
BASE = "https://hf-mirror.com/circlestone-labs/Anima/resolve/main/split_files"
FILES = [
    {"key": "vae", "url": f"{BASE}/vae/qwen_image_vae.safetensors", "dir": "vae", "name": "qwen_image_vae.safetensors",
     "size": 253806246, "sha256": "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"},
    {"key": "te", "url": f"{BASE}/text_encoders/qwen_3_06b_base.safetensors", "dir": "text_encoders", "name": "qwen_3_06b_base.safetensors",
     "size": 1192135096, "sha256": "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"},
    {"key": "base", "url": f"{BASE}/diffusion_models/anima-base-v1.0.safetensors", "dir": "diffusion_models", "name": "anima-base-v1.0.safetensors",
     "size": 4182218328, "sha256": "bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e"},
    {"key": "wai", "url": "https://hf-mirror.com/LarryAIDraw/WAI-ANIMA1/resolve/main/WAI-ANIMA1.safetensors", "dir": "diffusion_models", "name": "WAI-ANIMA1.safetensors",
     "size": 4182233976, "sha256": "9d5a1e1393c2978d6a979fab38fb0dee00bc2a94e354196c9f3cf2f6f56d5fbf"},
]
LOG.parent.mkdir(parents=True, exist_ok=True)
_log_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {msg}"
    with _log_lock:
        print(line, flush=True)
        try:
            with LOG.open("a", encoding="utf-8") as fp:
                fp.write(line + "\n")
        except Exception:  # noqa: BLE001
            pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(4 * MIB), b""):
            h.update(block)
    return h.hexdigest()


def scan_written_chunks(path: Path, size: int, chunk: int) -> set[int]:
    """Preallocated .part files have zeros for missing chunks; a non-zero 4MB block means data was written."""
    done: set[int] = set()
    total = (size + chunk - 1) // chunk
    zero = bytes(4 * MIB)
    with path.open("rb") as fp:
        for i in range(total):
            start = i * chunk
            end = min(size, start + chunk)
            fp.seek(start)
            has_data = False
            pos = start
            while pos < end:
                want = min(4 * MIB, end - pos)
                buf = fp.read(want)
                if not buf:
                    break
                if buf != zero[: len(buf)]:
                    has_data = True
                    break
                pos += want
            if has_data:
                done.add(i)
    return done


def fetch_piece(url: str, start: int, end: int, label: str) -> bytes:
    want = end - start + 1
    last_err = ""
    # curl.exe with --resolve + --http1.1 on 4MB ranges works reliably here; rotate the 5 hf-mirror IPs.
    for attempt in range(1, 9):
        with _ip_lock:
            ip = HF_IPS[next(_ip_cycle) % len(HF_IPS)]
        cmd = [
            "curl.exe", "--http1.1", "-sS", "-L", "--fail",
            "--connect-timeout", "6", "--max-time", "35",
            "--resolve", f"hf-mirror.com:443:{ip}",
            "-r", f"{start}-{end}", url,
        ]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=42)
            if p.returncode == 0 and len(p.stdout) == want:
                return p.stdout
            err = (p.stderr or b"").decode("utf-8", "replace").replace("\n", " ").strip()[:140]
            last_err = f"curl rc={p.returncode} len={len(p.stdout)} {err}"
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {str(e)[:120]}"
        log(f"RETRY {label} ip={ip} {attempt}/8 bytes={want} time={time.time()-t0:.1f}s: {last_err}")
        time.sleep(min(3.0, 0.6 * attempt))
    # local proxy fallback (curl via HTTP proxy)
    for attempt in range(1, 3):
        cmd = [
            "curl.exe", "--http1.1", "-sS", "-L", "--fail", "--connect-timeout", "8", "--max-time", "60",
            "-x", PROXY, "-r", f"{start}-{end}", url,
        ]
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=70)
            if p.returncode == 0 and len(p.stdout) == want:
                return p.stdout
            last_err = f"proxy curl rc={p.returncode} len={len(p.stdout)}"
        except Exception as e:  # noqa: BLE001
            last_err = f"proxy {type(e).__name__}: {str(e)[:100]}"
        log(f"RETRY {label} proxy {attempt}/2 bytes={want}: {last_err}")
    raise RuntimeError(f"piece {start}-{end} failed: {last_err}")


def download_file(f: dict, concurrency: int, chunk: int) -> None:
    out_dir = MODELS / f["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    final_file = out_dir / f["name"]
    size, want_sha = f["size"], f["sha256"]
    if final_file.is_file() and final_file.stat().st_size == size:
        log(f"VERIFY exists {final_file.name} ({size} bytes) sha256...")
        h = sha256_file(final_file)
        if h == want_sha:
            log(f"SKIP verified {final_file}")
            return
        log(f"WARN hash mismatch {final_file.name}: {h} != {want_sha}; removing")
        final_file.unlink()

    part = out_dir / (f["name"] + ".part")
    total = (size + chunk - 1) // chunk
    if part.is_file() and part.stat().st_size == size:
        done = scan_written_chunks(part, size, chunk)
        log(f"RESUME {f['name']} {len(done)}/{total} chunks present ({chunk // MIB}MB chunks)")
    else:
        part.unlink(missing_ok=True)
        with part.open("wb") as fp:
            fp.truncate(size)
        done = set()

    missing = [i for i in range(total) if i not in done]
    done_bytes = sum(min(size, (i + 1) * chunk) - i * chunk for i in done)
    log(f"START {f['name']} size={size} chunks={total} missing={len(missing)} concurrency={concurrency} chunk={chunk // MIB}MB")
    lock = threading.Lock()
    state = {"done": len(done), "bytes": done_bytes, "start": time.time()}
    stop_flag = threading.Event()

    def progress_loop():
        while not stop_flag.wait(20):
            elapsed = max(1e-6, time.time() - state["start"])
            with lock:
                c, b = state["done"], state["bytes"]
            log(f"PROGRESS {f['name']} {c}/{total} chunks {b / MIB:.1f}/{size / MIB:.1f} MB this-run-avg={b / MIB / elapsed:.2f} MB/s")

    def work(i: int) -> None:
        start = i * chunk
        end = min(size, start + chunk) - 1
        buf = fetch_piece(f["url"], start, end, f"{f['name']}#{i}")
        # Windows Python has no os.pwrite; use an independent file handle per chunk (offsets don't overlap).
        with part.open("r+b") as fp:
            fp.seek(start)
            fp.write(buf)
        with lock:
            state["done"] += 1
            state["bytes"] += len(buf)

    pt = threading.Thread(target=progress_loop, daemon=True)
    pt.start()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = {ex.submit(work, i): i for i in missing}
            for fut in as_completed(futs):
                fut.result()
    finally:
        stop_flag.set()
    log(f"ALL_CHUNKS {f['name']} downloaded; verifying sha256...")
    h = sha256_file(part)
    if h != want_sha:
        raise RuntimeError(f"sha256 mismatch {f['name']}: {h} != {want_sha}")
    final_file.unlink(missing_ok=True)
    part.replace(final_file)
    log(f"DONE {final_file} {size} bytes sha256={h}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma separated keys: vae,te,base,wai (default all)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args()
    keys = {k.strip() for k in args.only.split(",") if k.strip()}
    files = [f for f in FILES if not keys or f["key"] in keys]
    if not files:
        print(f"no files matched --only {args.only!r}", file=sys.stderr)
        return 2
    for f in files:
        download_file(f, args.concurrency, args.chunk_mb * MIB)
    log("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())