#!/usr/bin/env python3
"""可选：用 Qwen3-8B（llama.cpp GGUF）自动造验收提示词 → config/prompts_auto.txt

背景：原流程图的提示词模型叫「Kano Qwen3-8B」，公开渠道查无此模（见知识库核验笔记），
      这里用官方 Qwen3-8B Q4_K_M 顶上（ENABLE_PROMPT_HELPER=1 时 fetch_assets.py 会下载）。
流程：起 llama-server（本地端口）→ 让它按角色描述写几条 danbooru tag 提示词 → 停掉 server（释放 ~5–6GB 显存）
      验收脚本 generate_eval.py 会优先读 config/prompts_auto.txt。
不启用也没关系：config/prompts.txt 里手写几条一样用。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from common import ENV, M, ROOT, log


def find_server() -> Path | None:
    root = ROOT / "vendor" / "llama.cpp"
    if not root.is_dir():
        return None
    for p in root.rglob("llama-server"):
        if p.is_file():
            return p
    return None


def wait_health(port: int, timeout: int = 180) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return False


def chat(port: int, prompt: str, n: int = 1) -> str:
    body = {
        "model": "qwen",
        "messages": [
            {"role": "system", "content": "You write Danbooru-style Stable Diffusion prompts. Output only lowercase comma-separated tags, no explanations, no score tags, no character names."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.9,
        "top_p": 0.9,
        "max_tokens": 160,
        "n": n,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    return "\n".join(c["message"]["content"] for c in data.get("choices", []))


def main() -> int:
    if ENV.get("ENABLE_PROMPT_HELPER", "0") != "1":
        log("prompt", "ENABLE_PROMPT_HELPER=0 → 跳过（用 config/prompts.txt 手写提示词即可）")
        return 0
    exe = find_server()
    gguf = M("qwen", ENV.get("QWEN_GGUF_FILE", "Qwen3-8B-Q4_K_M.gguf"))
    if not exe or not gguf.is_file():
        log("prompt", f"缺 llama-server({exe}) 或 GGUF({gguf}) → 跳过，退回 config/prompts.txt")
        return 0

    port = int(ENV.get("PROMPT_HELPER_PORT", "18080"))
    trigger = ENV.get("TRIGGER", "char_lora")
    desc = ENV.get("CHAR_DESC", "anime girl")
    log("prompt", f"起 llama-server 127.0.0.1:{port}（模型 {gguf.name}）…")
    proc = subprocess.Popen(
        [str(exe), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-c", "4096", "-ngl", "99",
         "--log-disable"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        if not wait_health(port):
            log("prompt", "llama-server 没起来 → 跳过")
            return 0
        prompts = []
        ask = (
            f"Character: {desc}. Write 6 different Stable Diffusion XL Illustrious prompt lines for evaluating a character LoRA. "
            f"Each line is ONE line: start with the tag `{trigger}`, then `1girl, solo, ` + 10-16 danbooru tags "
            f"(pose, framing, clothing, lighting, scene). Lowercase, underscores inside tags, comma separated, no quotes, no numbering."
        )
        try:
            txt = chat(port, ask)
        except Exception as e:  # noqa: BLE001
            log("prompt", f"请求 Qwen 失败：{e!r} → 跳过")
            return 0
        for ln in txt.splitlines():
            s = ln.strip().strip("-*` \"'")
            if not s or "," not in s:
                continue
            if not all(ord(ch) < 128 for ch in s):
                continue
            if "score_" in s:
                continue
            if not s.lower().startswith(trigger.lower()):
                s = f"{trigger}, {s}"
            prompts.append(s)
        prompts = list(dict.fromkeys(prompts))[:4]
        if not prompts:
            log("prompt", f"没解析出提示词：{txt[:200]!r}")
            return 0
        out = ROOT / "config" / "prompts_auto.txt"
        out.write_text("\n".join(prompts) + "\n", encoding="utf-8")
        log("prompt", f"写好 {len(prompts)} 条 → {out}")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()
        log("prompt", "llama-server 已停（释放显存）")


if __name__ == "__main__":
    sys.exit(main())