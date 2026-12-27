#!/usr/bin/env python3
"""STEP 5 自动验收（对应流程图 Stage B / C 与「三维验收」的自动部分）

对 data/05_lora_models/ 里的每个 epoch 档（最多 EVAL_MAX_CKPTS 个）：
  1) 用固定 seed × config/prompts.txt 的提示词（{trigger} 占位）出 832×1216 基图（Stage B：原生 1MP 同态）
  2) Hires.fix 1.5× + denoise 0.33（Stage C）
  3) A/B 测试：同一张图，带触发词 vs 不带触发词（A/B 提示词测试）
  4) 汇总 06_eval/compare_grid.png（各 epoch 同 prompt 同 seed 横排）+ report.html

说明：ADetailer（Stage D）与局部重绘（Stage E）留在 WebUI/ComfyUI 手工做——见 WORKFLOW.md。
用到的库：diffusers / peft / omegaconf（install.sh 已装）。显存 ≥ 10GB 即可跑（fp16）。
"""
from __future__ import annotations

import argparse
import gc
import html
import os
import re
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from common import D, ENV, M, ROOT, log

NEG = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, "
    "worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry"
)


def load_prompts() -> list[str]:
    trigger = ENV.get("TRIGGER", "char_lora")
    auto = ROOT / "config" / "prompts_auto.txt"
    src = auto if auto.is_file() and auto.read_text(encoding="utf-8").strip() else ROOT / "config" / "prompts.txt"
    out = []
    for ln in src.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s.replace("{trigger}", trigger))
    if not out:
        out = [f"{trigger}, 1girl, solo, upper body, looking at viewer, white background"]
    return out


def ckpt_sort_key(p: Path):
    """按版本 -> epoch 排序；无编号的最终档排在 `-000xxx` 编号档之后。

    例：v1-000002 < v1-000014 < v1 < v2-000001 < v2
    纯数字段补零，避免 v10 排到 v2 前面。
    """
    stem = p.stem
    m = re.match(r"^(?P<base>.*?)-(?P<num>\d+)$", stem)
    if m:
        base, is_final, num = m.group("base"), 0, int(m.group("num"))
    else:
        base, is_final, num = stem, 1, 0
    natural_base = re.sub(r"(\d+)", lambda x: f"{int(x.group(1)):08d}", base).lower()
    return (natural_base, is_final, num, p.stat().st_mtime)


def pick_ckpts(d: Path, maxn: int) -> list[Path]:
    files = sorted([p for p in d.glob("*.safetensors") if p.is_file()], key=ckpt_sort_key)
    if len(files) <= maxn or maxn <= 0:
        return files
    if maxn == 1:
        return [files[-1]]
    # 均匀抽：包含最后一档
    idx = sorted({round(i * (len(files) - 1) / (maxn - 1)) for i in range(maxn)})
    return [files[i] for i in idx]


def make_pipe(base: str):
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionXLPipeline

    # from_single_file 需要 SDXL config/tokenizer；纯净云机上默认允许从 HF/HF_ENDPOINT
    # 拉取。真离线环境可设 HF_HUB_OFFLINE=1 或 EVAL_LOCAL_FILES_ONLY=1。
    local_only = os.environ.get("EVAL_LOCAL_FILES_ONLY", "0") == "1" or os.environ.get(
        "HF_HUB_OFFLINE", "0"
    ).strip().lower() in {"1", "true", "yes"}
    pipe = StableDiffusionXLPipeline.from_single_file(
        base, torch_dtype=torch.float16, use_safetensors=True, local_files_only=local_only
    )
    try:
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    except Exception as e:  # noqa: BLE001
        log("eval", f"EulerAncestral 切换失败，用默认 scheduler：{e!r}")
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_vae_tiling()
    return pipe


def unload_lora(pipe) -> None:
    try:
        pipe.unload_lora_weights()
    except Exception:  # noqa: BLE001
        try:
            pipe.delete_adapters(["default"])
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=str(D("05_lora_models")))
    ap.add_argument("--base", default=str(M(ENV.get("BASE_MODEL_FILE", "Illustrious-XL-v2.0.safetensors"))))
    ap.add_argument("--out", default=str(D("06_eval")))
    ap.add_argument("--ckpts", nargs="*", default=None, help="显式指定 checkpoint（默认自动挑）")
    ap.add_argument("--prompts", nargs="*", default=None, help="显式指定提示词（默认读 config/prompts*.txt）")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        log("eval", "没有 CUDA GPU → 跳过验收出图")
        return 1
    base = Path(args.base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.ckpts:
        ckpts = [Path(x) for x in args.ckpts]
    else:
        allc = pick_ckpts(Path(args.models_dir), int(ENV.get("EVAL_MAX_CKPTS", "6")))
        ckpts = allc
    if not ckpts:
        log("eval", "没找到任何 LoRA checkpoint（05_lora_models/*.safetensors）")
        return 1
    prompts = args.prompts or load_prompts()
    seeds = [int(x) for x in ENV.get("EVAL_SEEDS", "1001").split(",") if x.strip()]
    W, H = [int(x) for x in ENV.get("EVAL_SIZE", "832x1216").lower().split("x")]
    steps = int(ENV.get("EVAL_STEPS", "28"))
    cfg = float(ENV.get("EVAL_CFG", "5.0"))
    do_hires = ENV.get("EVAL_HIRES", "1") == "1"
    hscale = float(ENV.get("HIRES_SCALE", "1.5"))
    hden = float(ENV.get("HIRES_DENOISE", "0.33"))
    hsteps = int(ENV.get("HIRES_STEPS", "20"))

    from diffusers import StableDiffusionXLImg2ImgPipeline

    log("eval", f"ckpt {len(ckpts)} 个 × prompt {len(prompts)} 条 × seed {len(seeds)} 个；size {W}x{H}, steps {steps}, cfg {cfg}")
    try:
        pipe = make_pipe(str(base))
    except Exception as e:  # noqa: BLE001
        log("eval", f"✗ 底模加载失败：{e!r}")
        return 1
    img2img = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe) if do_hires else None
    if img2img is not None:
        try:
            img2img.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
        except Exception:  # noqa: BLE001
            pass
        img2img.set_progress_bar_config(disable=True)

    grid_rows: list[tuple[str, Image.Image]] = []
    all_files: list[tuple[str, list[str]]] = []
    for ci, ck in enumerate(ckpts, 1):
        tag = ck.stem
        log("eval", f"[{ci}/{len(ckpts)}] {ck.name} 加载 LoRA…")
        try:
            unload_lora(pipe)
            pipe.load_lora_weights(str(ck), adapter_name="default")
        except Exception as e:  # noqa: BLE001
            log("eval", f"✗ 加载 {ck.name} 失败：{e!r}（跳过这个 ckpt）")
            unload_lora(pipe)
            continue

        saved: list[str] = []
        d_ck = out / tag
        d_ck.mkdir(exist_ok=True)
        n = 0
        try:
            for pi, prompt in enumerate(prompts):
                for si, seed in enumerate(seeds):
                    g = torch.Generator("cuda").manual_seed(seed)
                    im = pipe(
                        prompt=prompt, negative_prompt=NEG, width=W, height=H,
                        num_inference_steps=steps, guidance_scale=cfg, generator=g,
                    ).images[0]
                    name = f"p{pi + 1}_s{seed}"
                    p_base = d_ck / f"{name}_base.png"
                    im.save(p_base)
                    saved.append(str(p_base.relative_to(out)))
                    n += 1
                    if img2img is not None:
                        hw, hh = int(W * hscale) // 8 * 8, int(H * hscale) // 8 * 8
                        im_up = im.resize((hw, hh), Image.Resampling.LANCZOS)
                        g2 = torch.Generator("cuda").manual_seed(seed)
                        hi = img2img(
                            prompt=prompt, negative_prompt=NEG, image=im_up,
                            strength=hden, num_inference_steps=hsteps, guidance_scale=cfg, generator=g2,
                        ).images[0]
                        p_hi = d_ck / f"{name}_hires.png"
                        hi.save(p_hi)
                        saved.append(str(p_hi.relative_to(out)))
                        if pi == 0 and si == 0:
                            grid_rows.append((tag, hi))
                    elif pi == 0 and si == 0:
                        grid_rows.append((tag, im))
                    # A/B：每个 ckpt 只做第一组 prompt×seed
                    if pi == 0 and si == 0:
                        trig = ENV.get("TRIGGER", "char_lora").strip()
                        if trig:
                            # 只去触发词整词，避免 TRIGGER 是别的 tag 的子串时误伤（例：art 命中 smart）
                            off = re.sub(
                                rf"(?<![A-Za-z0-9_]){re.escape(trig)}(?![A-Za-z0-9_])", "", prompt, count=1
                            )
                            off = re.sub(r"^\s*,+\s*", "", off)
                            off = re.sub(r",\s*,", ",", off).strip() or "1girl, solo"
                        else:
                            off = prompt
                        g3 = torch.Generator("cuda").manual_seed(seed)
                        im_off = pipe(
                            prompt=off, negative_prompt=NEG, width=W, height=H,
                            num_inference_steps=steps, guidance_scale=cfg, generator=g3,
                        ).images[0]
                        p_off = d_ck / f"{name}_no_trigger.png"
                        im_off.save(p_off)
                        saved.append(str(p_off.relative_to(out)))
                        # 并排对比图
                        pair = Image.new("RGB", (im.width * 2, im.height), (255, 255, 255))
                        pair.paste(im, (0, 0))
                        pair.paste(im_off, (im.width, 0))
                        p_pair = d_ck / f"{name}_AB_trigger_left.png"
                        pair.save(p_pair)
                        saved.append(str(p_pair.relative_to(out)))
        except Exception as e:  # noqa: BLE001
            log("eval", f"✗ {ck.name} 出图出错：{e!r}")
        finally:
            unload_lora(pipe)
            gc.collect()
            torch.cuda.empty_cache()
        all_files.append((tag, saved))
        log("eval", f"  ✓ {tag}: {n} 组图 → {d_ck}")

    if img2img is not None:
        del img2img
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # 横排对比图
    if grid_rows:
        th = 520
        thumbs = []
        for tag, im in grid_rows:
            k = th / im.height
            thumbs.append((tag, im.resize((int(im.width * k), th), Image.Resampling.LANCZOS)))
        if thumbs:
            pad = 8
            label_h = 26
            total_w = sum(t.width for _, t in thumbs) + pad * (len(thumbs) + 1)
            canvas = Image.new("RGB", (total_w, th + label_h + pad * 2), (30, 30, 30))
            dr = ImageDraw.Draw(canvas)
            x = pad
            for tag, t in thumbs:
                canvas.paste(t, (x, label_h + pad))
                dr.text((x + 4, 6), tag, fill=(255, 255, 255))
                x += t.width + pad
            canvas.save(out / "compare_grid.png")
            log("eval", f"对比图 → {out / 'compare_grid.png'}")

    # report.html
    rows_html = []
    for tag, files in all_files:
        ims = "\n".join(f'<div><img loading="lazy" src="{html.escape(f)}"><p>{html.escape(Path(f).name)}</p></div>' for f in files)
        rows_html.append(f"<h2>{html.escape(tag)}</h2><div class='row'>{ims}</div>")
    page = (
        "<!doctype html><meta charset='utf-8'><title>LoRA 验收</title>"
        "<style>body{background:#111;color:#eee;font-family:sans-serif;margin:16px}"
        ".row{display:flex;flex-wrap:wrap;gap:10px} .row div{width:300px}"
        ".row img{width:100%;border-radius:6px;background:#000}</style>"
        f"<h1>LoRA 验收对比 · {html.escape(ENV.get('TRIGGER', ''))}</h1>"
        + ("<p>总对比图：<a href='compare_grid.png'>compare_grid.png</a></p>" if grid_rows else "")
        + "\n".join(rows_html)
    )
    (out / "report.html").write_text(page, encoding="utf-8")
    log("eval", f"完成 → {out / 'report.html'}")
    return 0 if all_files else 1


if __name__ == "__main__":
    sys.exit(main())