#!/usr/bin/env python3
"""下载全部资产（全部走 HF_ENDPOINT，默认 hf-mirror.com，国内云机可用）

  models/Illustrious-XL-v2.0.safetensors        ~6.9 GB  底模（OnomaAIResearch/Illustrious-XL-v2.0，非 gated）
  models/wd14/model.onnx + selected_tags.csv    ~1.2 GB   WD14 EVA02-Large v3 tagger
  models/RealESRGAN_x4plus_anime_6B.pth          17.9 MB  动漫 4× 超分（ximso/... 镜像，原版 release 同文件）
  models/qwen/Qwen3-8B-Q4_K_M.gguf               ~5.0 GB  （仅 ENABLE_PROMPT_HELPER=1 时）替代「Kano Qwen3-8B」
  vendor/llama.cpp/llama-server                            （仅 ENABLE_PROMPT_HELPER=1 时）llama.cpp 预编译二进制

可单独跑：python scripts/fetch_assets.py --only base,tagger,esrgan
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

from common import ENV, M, ROOT, fmt_size, load_env, log

# 让 huggingface_hub 走镜像（必须在 import 之前设好）
load_env()
os.environ.setdefault("HF_ENDPOINT", ENV.get("HF_ENDPOINT", "https://hf-mirror.com"))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def _size(p: Path) -> int:
    return p.stat().st_size if p.is_file() else 0


def hf_dl(repo: str, filename: str, local_dir: Path, min_bytes: int, max_bytes: int | None = None) -> Path | None:
    """下载单个文件到 local_dir；已存在且大小合理就跳过。失败返回 None（不抛）。"""
    dst = local_dir / filename
    if _size(dst) >= min_bytes and (max_bytes is None or _size(dst) <= max_bytes * 1.05):
        log("assets", f"已有 {dst.relative_to(ROOT)} ({fmt_size(_size(dst))}) → 跳过")
        return dst
    try:
        from huggingface_hub import hf_hub_download

        local_dir.mkdir(parents=True, exist_ok=True)
        log("assets", f"下载 {repo}/{filename} → {dst} ...")
        p = hf_hub_download(repo_id=repo, filename=filename, local_dir=str(local_dir))
        p = Path(p)
        if p.resolve() != dst.resolve():
            shutil.copyfile(p, dst)
        sz = _size(dst)
        if sz < min_bytes:
            log("assets", f"⚠ {filename} 只有 {fmt_size(sz)}，疑似不完整：{dst}")
            return None
        log("assets", f"OK {filename} ({fmt_size(sz)})")
        return dst
    except Exception as e:  # noqa: BLE001
        log("assets", f"✗ 下载失败 {repo}/{filename}: {e!r}")
        return None


def fetch_base():
    return hf_dl(
        ENV.get("BASE_MODEL_REPO", "OnomaAIResearch/Illustrious-XL-v2.0"),
        ENV.get("BASE_MODEL_FILE", "Illustrious-XL-v2.0.safetensors"),
        M(),
        min_bytes=6_000_000_000,
    )


def fetch_tagger():
    d = M("wd14")
    repo = ENV.get("TAGGER_REPO", "SmilingWolf/wd-eva02-large-tagger-v3")
    a = hf_dl(repo, "model.onnx", d, min_bytes=300_000_000)
    b = hf_dl(repo, "selected_tags.csv", d, min_bytes=100_000)
    return a if (a and b) else None


def fetch_esrgan():
    return hf_dl(
        ENV.get("ESRGAN_REPO", "ximso/RealESRGAN_x4plus_anime_6B"),
        ENV.get("ESRGAN_FILE", "RealESRGAN_x4plus_anime_6B.pth"),
        M(),
        min_bytes=17_000_000,
        max_bytes=19_000_000,
    )


def fetch_qwen():
    return hf_dl(
        ENV.get("QWEN_GGUF_REPO", "Qwen/Qwen3-8B-GGUF"),
        ENV.get("QWEN_GGUF_FILE", "Qwen3-8B-Q4_K_M.gguf"),
        M("qwen"),
        min_bytes=4_800_000_000,
    )


def find_llama_server(root: Path) -> Path | None:
    hit = list(root.rglob("llama-server")) if root.is_dir() else []
    for p in hit:
        if p.is_file():
            return p
    return None


def fetch_llama():
    """从 GitHub releases 下 llama.cpp 的 ubuntu-x64 CPU 预编译包，解到 vendor/llama.cpp/。"""
    dest = ROOT / "vendor" / "llama.cpp"
    exe = find_llama_server(dest)
    if exe:
        log("assets", f"已有 llama-server → {exe}")
        return exe
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest",
            headers={"User-Agent": "illustrious-lora-pipeline"},
        )
        rel = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
        asset = None
        for a in rel.get("assets", []):
            n = a["name"]
            if n.startswith("llama-") and n.endswith("-bin-ubuntu-x64.tar.gz"):
                asset = a
                break
        if not asset:
            log("assets", "✗ 没在 llama.cpp 最新 release 里找到 ubuntu-x64 包（跳过，提示词助手不可用）")
            return None
        dest.mkdir(parents=True, exist_ok=True)
        tgz = dest / asset["name"]
        log("assets", f"下载 {asset['name']} ({fmt_size(asset['size'])}) ...")
        urllib.request.urlretrieve(asset["browser_download_url"], tgz)
        with tarfile.open(tgz) as tf:
            tf.extractall(dest)
        tgz.unlink(missing_ok=True)
        exe = find_llama_server(dest)
        if exe:
            exe.chmod(0o755)
            log("assets", f"OK llama-server → {exe}")
        else:
            log("assets", "✗ 解压后没找到 llama-server")
        return exe
    except Exception as e:  # noqa: BLE001
        log("assets", f"✗ llama.cpp 下载失败（不影响训练）：{e!r}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="逗号分隔：base,tagger,esrgan,qwen,llama（默认按配置全下）")
    args = ap.parse_args()
    who = {x.strip() for x in args.only.split(",") if x.strip()}
    prompt_helper = ENV.get("ENABLE_PROMPT_HELPER", "0") == "1"

    results = {}
    if not who or "base" in who:
        results["base"] = fetch_base() is not None
    if not who or "tagger" in who:
        results["tagger"] = fetch_tagger() is not None
    if not who or "esrgan" in who:
        results["esrgan"] = fetch_esrgan() is not None
    if (not who and prompt_helper) or "qwen" in who:
        results["qwen"] = fetch_qwen() is not None
    if (not who and prompt_helper) or "llama" in who:
        results["llama"] = fetch_llama() is not None

    log("assets", "结果：" + ", ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in results.items()))
    if not results.get("base", True):
        log("assets", "底模没下成：检查网络 / HF_ENDPOINT，或手动把 Illustrious-XL-v2.0.safetensors 放到 models/")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())