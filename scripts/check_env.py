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

    # torch / GPU
    try:
        import torch

        print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {name}  {mem:.1f} GB  CC={torch.cuda.get_device_capability(0)}")
            if mem < 15.5:
                print("  ⚠ 显存 < 16GB：SDXL LoRA dim32 bs2 可能 OOM（把 BATCH_SIZE 改 1 或换 16GB+ 卡）")
                ok = False
            if torch.cuda.get_device_capability(0)[0] >= 9 and float(torch.__version__.split("+")[0][:3] or 0) < 2.7:
                print("  ⚠ Blackwell(50系) 需要 torch ≥ 2.7 + cu128")
        else:
            print("  ⚠ 没有可用 CUDA GPU：训练/超分跑不了（数据步骤仍可跑）")
            ok = False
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