#!/usr/bin/env python3
"""环境自检：GPU / 显存 / 磁盘 / 依赖 / 模型是否就位。"""
from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

from common import ENV, M, ROOT, fmt_size


def main() -> int:
    ok = True
    print(f"ROOT = {ROOT}")
    # 磁盘
    du = shutil.disk_usage(str(ROOT))
    print(f"磁盘：总 {fmt_size(du.total)} / 余 {fmt_size(du.free)}")
    if du.free < 40 * 1024**3:
        print("  ⚠ 剩余 < 40GB：底模 6.9GB + 输出/样例可能不够")

    # torch / GPU（本流水线只支持 NVIDIA CUDA）
    try:
        import torch

        print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
        if getattr(torch.version, "hip", None):
            print(f"  ✗ 检测到 AMD ROCm/HIP（hip {torch.version.hip}）：本流水线只支持 NVIDIA CUDA"
                  "（sd-scripts / onnxruntime-gpu / spandrel 超分 / diffusers 验收全是 CUDA 路径）→ 换 NVIDIA 卡 + CUDA 镜像")
            ok = False
        elif torch.version.cuda is None:
            print(f"  ✗ 当前 torch 不是 CUDA 版（CPU-only）：需要 NVIDIA CUDA 版 torch → 换镜像或设 TORCH_INDEX_URL 重装")
            ok = False
        elif not torch.cuda.is_available():
            print("  ⚠ 没有可用 NVIDIA CUDA GPU：训练/超分/验收跑不了（数据步骤仍可跑）")
            ok = False
        else:
            name = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            major, minor = torch.cuda.get_device_capability(0)
            print(f"GPU: {name}  {mem:.1f} GB  CC={major}.{minor}")
            try:
                cv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
            except Exception:  # noqa: BLE001
                cv = (0, 0)
            if major < 8:
                print(f"  ⚠ CC {major}.{minor} < 8.0（V100/T4/20 系等）：不支持 bf16 硬件加速，训练会失败或极慢 → 换 30 系及以上（Ampere+）")
                ok = False
            if major >= 10 and cv < (2, 7):
                print("  ⚠ Blackwell(50系) 需要 torch ≥ 2.7 + cu128（pipeline.env 设 TORCH_INDEX_URL=.../cu128 重装）")
                ok = False
            if mem < 15.5:
                print("  ⚠ 显存 < 16GB：SDXL LoRA dim32 bs2 会 OOM（换 16GB+ 卡，或 BATCH_SIZE=1 勉强试）")
                ok = False
            elif mem < 23:
                print("  → 16GB 档方案：保持 GRADIENT_CHECKPOINTING=1、BATCH_SIZE=2（OOM→1）、TRAIN_TEXT_ENCODER=0、CACHE_LATENTS=1")
            elif mem < 30:
                print("  → 24GB 档方案（3090/4090）：默认 bs=2+GC；可试 GRADIENT_CHECKPOINTING=0（更快）或 BATCH_SIZE=4；TRAIN_TEXT_ENCODER=1 可试")
            else:
                print("  → 32GB+ 档方案（5090）：可试 GRADIENT_CHECKPOINTING=0 + BATCH_SIZE=4；确认 torch≥2.7+cu128")
    except Exception as e:  # noqa: BLE001
        print(f"✗ torch 不可用：{e!r}")
        ok = False

    # python 依赖
    for mod in ("PIL", "numpy", "accelerate", "diffusers", "transformers", "onnxruntime", "toml", "voluptuous"):
        try:
            m = importlib.import_module(mod)
            print(f"  {mod:<14} {getattr(m, '__version__', 'ok')}")
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ {mod}: {e!r}")
            ok = False

    # 资产
    checks = [
        ("底模", M(ENV.get("BASE_MODEL_FILE", "Illustrious-XL-v2.0.safetensors")), 6_000_000_000),
        ("WD14 onnx", M("wd14", "model.onnx"), 300_000_000),
        ("WD14 tags", M("wd14", "selected_tags.csv"), 100_000),
        ("ESRGAN", M(ENV.get("ESRGAN_FILE", "RealESRGAN_x4plus_anime_6B.pth")), 17_000_000),
        ("sd-scripts", ROOT / "vendor" / "sd-scripts" / "sdxl_train_network.py", 1000),
    ]
    for name, p, mn in checks:
        good = p.is_file() and p.stat().st_size >= mn
        print(f"  {'OK ' if good else '缺 '} {name:<10} {p}")
        if not good:
            ok = False

    print("自检结果:", "PASS" if ok else "FAIL（见上面 ⚠/✗/缺）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())