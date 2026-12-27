#!/usr/bin/env python3
"""公共工具：读 config/pipeline.env、路径、找图、日志、dhash、彩/黑白判定。

所有脚本都从这里拿 ROOT/ENV，方便把整个目录搬来搬去或做本地冒烟测试
（环境变量 LORA_ROOT 可覆盖 ROOT）。
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("LORA_ROOT") or Path(__file__).resolve().parent.parent).resolve()

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_env(path: Path | None = None) -> dict:
    """解析 KEY=VALUE 行（支持 # 注释、引号），环境变量优先。同时写回 os.environ。"""
    path = Path(path) if path else ROOT / "config" / "pipeline.env"
    env: dict[str, str] = {}
    if path.exists():
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            # 去行尾注释 + 去引号：
            #   KEY=value   # comment   → value
            #   KEY="a, b"  # comment   → a, b
            if len(v) >= 2 and v[0] in "\"'":
                end = v.find(v[0], 1)
                if end != -1:
                    v = v[1:end]
                else:
                    v = v[1:]
            else:
                v = re.split(r"\s+#", v, 1)[0].strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
            env[k] = os.environ.get(k, v)
    for k, v in env.items():
        os.environ.setdefault(k, v)
    return env


ENV = load_env()


def D(*parts: str) -> Path:
    """data/ 下的路径"""
    return ROOT.joinpath("data", *parts)


def M(*parts: str) -> Path:
    """models/ 下的路径"""
    return ROOT.joinpath("models", *parts)


def iter_images(d: Path, recursive: bool = False):
    d = Path(d)
    if not d.is_dir():
        return []
    it = d.rglob("*") if recursive else d.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith("_"))


def log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", flush=True)


def open_rgb(p: Path) -> Image.Image:
    """打开为 RGB（RGBA 用白底合成）。"""
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    return im.convert("RGB")


def dhash(img: Image.Image, hash_size: int = 8) -> int:
    """64 位差值哈希（纯 PIL+numpy，不依赖 imagehash）。"""
    im = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    bits = a[:, 1:] > a[:, :-1]
    out = 0
    for b in bits.flatten():
        out = (out << 1) | int(b)
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def color_ratio(img: Image.Image) -> float:
    """HSV 里饱和度 > 40 的像素占比；用来判彩图 / 黑白。"""
    im = img.convert("RGB")
    # 太大先缩一下，统计够用
    if max(im.size) > 512:
        im = im.resize((512, int(512 * im.height / im.width)) if im.width >= im.height else (int(512 * im.width / im.height), 512))
    hsv = np.asarray(im.convert("HSV"), dtype=np.uint8)
    s = hsv[:, :, 1]
    return float((s > 40).mean())


def is_color_image(img: Image.Image) -> tuple[bool, float]:
    r = color_ratio(img)
    return r >= float(ENV.get("COLOR_SAT_RATIO", "0.06")), r


def fmt_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def trigger_error(trigger: str) -> str | None:
    """TRIGGER 硬性错误（返回错误文本；None=合法）。"""
    t = (trigger or "").strip()
    if not t:
        return "TRIGGER 为空"
    if any(ch.isspace() for ch in t) or "," in t or "，" in t:
        return (
            f"TRIGGER={trigger!r} 不能含空格或逗号（字幕用 ', ' 分隔，keep_tokens 也只能锁整词；"
            "请用单个词，如 otanashi）"
        )
    return None


def trigger_warning(trigger: str) -> str | None:
    """TRIGGER 软性提醒（返回提醒文本；None=无需提醒）。"""
    t = (trigger or "").strip()
    if t == "char_lora":
        return "TRIGGER 还是占位符 char_lora，请改成角色专属、不撞常用 tag 的词（如 otanashi）"
    if len(t) > 32:
        return f"TRIGGER={t[:16]}… 偏长，越长越容易被 BPE 拆成多个 token（keep_tokens=1 只锁第 1 个 token）"
    return None


if __name__ == "__main__":
    print("ROOT =", ROOT)
    print("TRIGGER =", ENV.get("TRIGGER"), "| AUTO_MODE =", ENV.get("AUTO_MODE"))
    print("data dirs:", [p.name for p in (ROOT / "data").iterdir()] if (ROOT / "data").exists() else "N/A")
    sys.exit(0)