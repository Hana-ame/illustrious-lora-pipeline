#!/usr/bin/env python3
"""
resident_eval.py — 单进程全显存常驻 Anima LoRA 评测器

核心机制（阶段 B）：
1. 文本编码只算 1 次：启动时加载 Qwen3-0.6B TE，一次性把所有 eval_prompts、
   eval_baseline_prompts 与 negative_prompt 的 cross-attention embedding 全部
   编码并缓存到 CPU 内存，随即彻底卸载释放 TE（默认 84 张图零重复文本编码）。
2. DiT + VAE 全程常驻显存：DiT (~4.2GB BF16) 与 2D Qwen-Image VAE (~0.5GB BF16)
   全程仅加载 1 次，31 次进程冷启归零。
3. 低秩常驻 + 零漂移热切 LoRA：
   - 仅将低秩因子 (down, up, scale) 常驻 GPU（rank32 ~92MB / rank64 ~184MB），
     相比常驻稠密 delta 节省约 3.8GB 显存，24GB 4090/4090D 更稳；
   - 切换权重系数 (0.8 / 1.0 / 1.2) 时逐层现算 W_orig + (up @ down) * (scale * w)
     覆写 GPU 参数（单次切换 < 0.2s，去噪前向零 hook 开销、零 BF16 累计漂移）。
4. 批量去噪 + 原子落盘 + 断点续跑：
   - torch.no_grad() + BF16 下按 infer_batch_size (默认 2，可调至 3-4) 批量去噪；
   - 每张图独立 seed generator，保证任意 batch_size 下像素级可复现；
   - 出完一张立刻原子写盘（.tmp.png -> .png），已存在文件自动跳过。

支持两种模式：
- --mode grid  : 常规评测（epoch_00_baseline + 指定 epochs × weights；可选 --fast_prompts / --fast_output_dir
                 在同一常驻进程内先出 4 条快验图，再继续完整评测，全程只加载一次 DiT/VAE/TE）
- --mode 5seed : 独立 5-seed 评测（60 组无触发词 base vs 指定 epoch/weight LoRA = 120 张）
"""
import argparse
import gc
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image, PngImagePlugin
from safetensors.torch import load_file

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("resident_eval")


@dataclass
class PromptItem:
    index: int
    prompt: str
    negative_prompt: str
    seed: int
    height: int
    width: int
    infer_steps: int
    guidance_scale: float
    flow_shift: float


def parse_prompt_file(
    path: Path,
    default_negative: str,
    default_height: int,
    default_width: int,
    default_steps: int,
    default_cfg: float,
    default_shift: float,
) -> List[PromptItem]:
    items: List[PromptItem] = []
    if not path.is_file():
        raise FileNotFoundError(f"Prompt 文件不存在: {path}")
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    idx = 0
    for line in raw_lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        idx += 1
        parts = line.split(" --")
        prompt = parts[0].strip()
        seed = 2100 + idx
        h, w = default_height, default_width
        steps = default_steps
        cfg = default_cfg
        shift = default_shift
        neg = default_negative
        for part in parts[1:]:
            part = part.strip()
            if not part:
                continue
            kv = part.split(" ", 1)
            opt = kv[0].strip()
            val = kv[1].strip() if len(kv) > 1 else ""
            if opt == "d":
                seed = int(val)
            elif opt == "h":
                h = int(val)
            elif opt == "w":
                w = int(val)
            elif opt == "s":
                steps = int(val)
            elif opt in ("g", "l"):
                cfg = float(val)
            elif opt == "fs":
                shift = float(val)
            elif opt == "n":
                neg = val
        if h % 32 != 0 or w % 32 != 0:
            raise ValueError(f"分辨率必须为 32 的倍数，第 {idx} 条为 {h}x{w}")
        items.append(
            PromptItem(
                index=idx,
                prompt=prompt,
                negative_prompt=neg,
                seed=seed,
                height=h,
                width=w,
                infer_steps=steps,
                guidance_scale=cfg,
                flow_shift=shift,
            )
        )
    return items


class AnimaLoRAHotSwapper:
    """
    低秩常驻、零漂移、亚秒级 Anima DiT LoRA 热切器。
    支持两种模式：
      - merge: 首次命中目标层时在 CPU 备份干净原始权重，仅在 GPU 存低秩 (down, up, scale)
               (~92MB r32 / ~184MB r64)；切权重系数时逐层现算 W = W_orig + (up @ down) * (scale * w)
               覆写 GPU 参数（省 ~3.8GB 显存、零前向 hook 开销、零 BF16 漂移）。
      - hook : 使用 PyTorch forward hook 动态叠加 LoRA，不修改原权重（省 CPU 内存）。
    """

    def __init__(self, anima: nn.Module, device: torch.device, mode: str = "merge"):
        self.anima = anima
        self.device = device
        self.mode = mode
        self.module_map: Dict[str, nn.Module] = {}
        for name, mod in anima.named_modules():
            if isinstance(mod, (nn.Linear, nn.Conv2d)):
                kohya_key = name.replace(".", "_")
                self.module_map[kohya_key] = mod

        # 干净原始权重备份（仅备份实际被 LoRA 修改过的层，常驻 CPU）
        self.clean_backups: Dict[str, torch.Tensor] = {}
        # 当前已加载 epoch 的低秩因子 (down, up, scale)，仅占 ~92-184MB GPU 显存
        self.active_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        self.current_multiplier: float = 0.0
        self.current_lora_path: Optional[Path] = None

    def _resolve_module(self, lora_prefix: str) -> Optional[Tuple[str, nn.Module]]:
        candidates = [lora_prefix]
        for strip in ("lora_unet_", "lora_dit_", "diffusion_model_", "net_"):
            if lora_prefix.startswith(strip):
                candidates.append(lora_prefix[len(strip):])
        for cand in candidates:
            if cand in self.module_map:
                return cand, self.module_map[cand]
        return None

    def unload(self) -> None:
        if self.mode == "merge":
            with torch.no_grad():
                for key in list(self.active_factors.keys()):
                    mod = self.module_map[key]
                    mod.weight.data.copy_(
                        self.clean_backups[key].to(device=mod.weight.device, dtype=mod.weight.dtype)
                    )
        else:
            for h in self.hooks:
                h.remove()
            self.hooks.clear()

        self.active_factors.clear()
        self.current_multiplier = 0.0
        self.current_lora_path = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def load_lora(self, lora_path: Path) -> int:
        t0 = time.perf_counter()
        self.unload()
        sd = load_file(str(lora_path), device="cpu")

        grouped: Dict[str, Dict[str, torch.Tensor]] = {}
        for k, v in sd.items():
            if k.endswith(".lora_down.weight"):
                prefix = k[: -len(".lora_down.weight")]
                grouped.setdefault(prefix, {})["down"] = v
            elif k.endswith(".lora_up.weight"):
                prefix = k[: -len(".lora_up.weight")]
                grouped.setdefault(prefix, {})["up"] = v
            elif k.endswith(".alpha"):
                prefix = k[: -len(".alpha")]
                grouped.setdefault(prefix, {})["alpha"] = v

        matched = 0
        with torch.no_grad():
            for prefix, parts in grouped.items():
                if "down" not in parts or "up" not in parts:
                    continue
                resolved = self._resolve_module(prefix)
                if resolved is None:
                    continue
                key, mod = resolved
                down = parts["down"].to(device=self.device, dtype=torch.bfloat16)
                up = parts["up"].to(device=self.device, dtype=torch.bfloat16)
                rank = down.shape[0]
                alpha = float(parts["alpha"].item()) if "alpha" in parts else float(rank)
                scale = alpha / float(rank)

                if self.mode == "merge" and key not in self.clean_backups:
                    self.clean_backups[key] = mod.weight.data.detach().to("cpu").clone()

                self.active_factors[key] = (down, up, scale)
                matched += 1

        if matched == 0:
            raise RuntimeError(
                f"LoRA {lora_path} 未匹配到任何 Anima DiT 层！请检查权重格式是否为 networks.lora_anima。"
            )

        if self.mode == "hook":
            self._register_hooks()

        self.current_lora_path = lora_path
        logger.info(
            "热载 LoRA 完成: %s (匹配 %d 层, 低秩常驻, 耗时 %.2fs)",
            lora_path.name,
            matched,
            time.perf_counter() - t0,
        )
        return matched

    def _register_hooks(self) -> None:
        for key, (down, up, scale) in self.active_factors.items():
            mod = self.module_map[key]

            def make_hook(d_mat: torch.Tensor, u_mat: torch.Tensor, s_val: float):
                def _hook(_module, inputs, output):
                    w = self.current_multiplier
                    if w == 0.0:
                        return output
                    x = inputs[0]
                    delta_out = torch.nn.functional.linear(
                        torch.nn.functional.linear(x, d_mat), u_mat
                    )
                    return output + delta_out * (s_val * w)
                return _hook

            self.hooks.append(mod.register_forward_hook(make_hook(down, up, scale)))

    def set_multiplier(self, multiplier: float) -> None:
        t0 = time.perf_counter()
        if self.mode == "merge":
            with torch.no_grad():
                for key, (down, up, scale) in self.active_factors.items():
                    mod = self.module_map[key]
                    base = self.clean_backups[key].to(device=self.device, dtype=torch.bfloat16)
                    if multiplier == 0.0:
                        mod.weight.data.copy_(base)
                    else:
                        eff = scale * multiplier
                        d32 = down.float()
                        u32 = up.float()
                        if isinstance(mod, nn.Linear):
                            delta = (u32 @ d32) * eff
                        elif d32.ndim == 4 and u32.ndim == 4:
                            delta = torch.einsum("orhw,rikl->oikl", u32, d32) * eff
                        else:
                            delta = (u32 @ d32).reshape(mod.weight.shape) * eff
                        mod.weight.data.copy_(base + delta.to(dtype=torch.bfloat16))
        self.current_multiplier = multiplier
        logger.info("热切 LoRA 权重系数 -> %.2f (耗时 %.3fs)", multiplier, time.perf_counter() - t0)


def precompute_all_text_embeds(
    unique_texts: List[str],
    te_model_path: str,
    anima: nn.Module,
    device: torch.device,
    sd_modules: dict,
) -> Dict[str, torch.Tensor]:
    """
    仅加载 1 次 Qwen3-0.6B Text Encoder，一次性编码全部 prompt + negative prompt，
    经过 anima._preprocess_text_embeds 后存入 CPU 内存，随后立即销毁释放 TE。
    """
    t0 = time.perf_counter()
    strategy_anima = sd_modules["strategy_anima"]
    strategy_base = sd_modules["strategy_base"]
    anima_utils = sd_modules["anima_utils"]
    clean_memory_on_device = sd_modules["clean_memory_on_device"]

    logger.info("加载 Qwen3 Text Encoder 一次性编码 %d 条不重复文本...", len(unique_texts))
    tokenize_strategy = strategy_anima.AnimaTokenizeStrategy(
        qwen3_path=te_model_path,
        t5_tokenizer_path=None,
        qwen3_max_length=512,
        t5_max_length=512,
    )
    strategy_base.TokenizeStrategy.set_strategy(tokenize_strategy)
    encoding_strategy = strategy_anima.AnimaTextEncodingStrategy()
    strategy_base.TextEncodingStrategy.set_strategy(encoding_strategy)

    text_encoder, _ = anima_utils.load_qwen3_text_encoder(
        te_model_path, dtype=torch.bfloat16, device=device
    )
    text_encoder.eval().requires_grad_(False)

    cache: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for text in unique_texts:
            tokens = tokenize_strategy.tokenize(text)
            embed = encoding_strategy.encode_tokens(tokenize_strategy, [text_encoder], tokens)
            crossattn_emb = anima._preprocess_text_embeds(
                source_hidden_states=embed[0].to(device),
                target_input_ids=embed[2].to(device),
                target_attention_mask=embed[3].to(device),
                source_attention_mask=embed[1].to(device),
            )
            mask = embed[3].to(device).bool()
            crossattn_emb[~mask] = 0
            cache[text] = crossattn_emb.detach().to("cpu", dtype=torch.bfloat16)

    del text_encoder
    gc.collect()
    clean_memory_on_device(device)
    logger.info(
        "全部 %d 条文本编码完成并已释放 Qwen3 TE 显存 (耗时 %.2fs)",
        len(cache),
        time.perf_counter() - t0,
    )
    return cache


def pad_and_stack_embeds(embeds: List[torch.Tensor], device: torch.device) -> torch.Tensor:
    """将 batch 内不同长度的 [1, L_i, D] crossattn embedding 补零对齐为 [B, max_L, D]"""
    max_len = max(e.shape[1] for e in embeds)
    dim = embeds[0].shape[2]
    bs = len(embeds)
    out = torch.zeros((bs, max_len, dim), dtype=torch.bfloat16, device=device)
    for i, e in enumerate(embeds):
        L = e.shape[1]
        out[i, :L, :] = e[0].to(device=device, dtype=torch.bfloat16)
    return out


def save_png_atomic(
    tensor_chw: torch.Tensor,
    out_path: Path,
    metadata: Dict[str, str],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.clamp(tensor_chw, -1.0, 1.0)
    x = ((x + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
    x = x.transpose(1, 2, 0)
    img = Image.fromarray(x)
    pnginfo = PngImagePlugin.PngInfo()
    for k, v in metadata.items():
        pnginfo.add_text(str(k), str(v))
    tmp_path = out_path.with_suffix(".tmp.png")
    img.save(tmp_path, format="PNG", pnginfo=pnginfo)
    os.replace(tmp_path, out_path)


def generate_batch_and_save(
    batch_items: List[Tuple[PromptItem, Path]],
    anima: nn.Module,
    vae: nn.Module,
    text_cache: Dict[str, torch.Tensor],
    device: torch.device,
    sd_modules: dict,
    tag_meta: Dict[str, str],
) -> None:
    anima_models = sd_modules["anima_models"]
    hunyuan_image_utils = sd_modules["hunyuan_image_utils"]
    randn_tensor = sd_modules["randn_tensor"]

    first = batch_items[0][0]
    bs = len(batch_items)
    h, w = first.height, first.width
    infer_steps = first.infer_steps
    guidance_scale = first.guidance_scale
    flow_shift = first.flow_shift

    num_ch = anima_models.Anima.LATENT_CHANNELS
    latent_list = []
    for item, _ in batch_items:
        g = torch.Generator(device="cpu")
        g.manual_seed(item.seed)
        z = randn_tensor(
            (1, num_ch, 1, h // 8, w // 8),
            generator=g,
            device=device,
            dtype=torch.bfloat16,
        )
        latent_list.append(z)
    latents = torch.cat(latent_list, dim=0)
    padding_mask = torch.zeros(
        (bs, 1, h // 8, w // 8), dtype=torch.bfloat16, device=device
    )

    cond_embeds = pad_and_stack_embeds([text_cache[it.prompt] for it, _ in batch_items], device)
    uncond_embeds = pad_and_stack_embeds(
        [text_cache[it.negative_prompt] for it, _ in batch_items], device
    )

    timesteps, sigmas = hunyuan_image_utils.get_timesteps_sigmas(infer_steps, flow_shift, device)
    timesteps = (timesteps / 1000.0).to(device=device, dtype=torch.bfloat16)
    do_cfg = guidance_scale != 1.0

    with torch.no_grad():
        for i, t in enumerate(timesteps):
            t_expand = t.expand(bs)
            noise_pred = anima(latents, t_expand, cond_embeds, padding_mask=padding_mask)
            if do_cfg:
                uncond_pred = anima(latents, t_expand, uncond_embeds, padding_mask=padding_mask)
                noise_pred = uncond_pred + guidance_scale * (noise_pred - uncond_pred)
            latents = hunyuan_image_utils.step(latents, noise_pred, sigmas, i).to(latents.dtype)

        # 逐张用常驻显存 VAE 解码并立刻落盘（避免解码峰值显存叠加）
        for i, (item, out_path) in enumerate(batch_items):
            z_i = latents[i : i + 1].to(device=device, dtype=vae.dtype)
            pixels = vae.decode_to_pixels(z_i)
            if pixels.ndim == 5:
                pixels = pixels.squeeze(2)
            pixels = pixels[0].to("cpu", dtype=torch.float32)
            meta = {
                "prompt": item.prompt,
                "negative_prompt": item.negative_prompt,
                "seed": str(item.seed),
                "steps": str(item.infer_steps),
                "guidance_scale": str(item.guidance_scale),
                "flow_shift": str(item.flow_shift),
                **tag_meta,
            }
            save_png_atomic(pixels, out_path, meta)


def run_prompt_set(
    items: List[PromptItem],
    out_dir: Path,
    infer_batch_size: int,
    anima: nn.Module,
    vae: nn.Module,
    text_cache: Dict[str, torch.Tensor],
    device: torch.device,
    sd_modules: dict,
    tag_meta: Dict[str, str],
) -> Tuple[int, int]:
    """执行整组 prompt 生成，已存在的 PNG 自动跳过，按相同配置分批去噪"""
    pending: List[Tuple[PromptItem, Path]] = []
    skipped = 0
    for item in items:
        out_path = out_dir / f"p{item.index:02d}_seed{item.seed}.png"
        if out_path.is_file() and out_path.stat().st_size > 0:
            skipped += 1
        else:
            pending.append((item, out_path))

    if not pending:
        logger.info("目录已完整跳过 (%d/%d): %s", skipped, len(items), out_dir)
        return 0, skipped

    groups: Dict[Tuple, List[Tuple[PromptItem, Path]]] = {}
    for pair in pending:
        it = pair[0]
        gkey = (it.height, it.width, it.infer_steps, it.guidance_scale, it.flow_shift)
        groups.setdefault(gkey, []).append(pair)

    generated = 0
    for g_items in groups.values():
        for start in range(0, len(g_items), infer_batch_size):
            batch = g_items[start : start + infer_batch_size]
            generate_batch_and_save(batch, anima, vae, text_cache, device, sd_modules, tag_meta)
            generated += len(batch)

    logger.info(
        "完成 %s: 新生成 %d 张，跳过 %d 张",
        out_dir,
        generated,
        skipped,
    )
    return generated, skipped


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anima 单进程全显存常驻评测器")
    p.add_argument("--mode", choices=["grid", "5seed"], default="grid")
    p.add_argument("--sd_scripts_dir", type=str, required=True)
    p.add_argument("--dit", type=str, required=True)
    p.add_argument("--text_encoder", type=str, required=True)
    p.add_argument("--vae", type=str, required=True)
    p.add_argument("--attn_mode", type=str, default="torch")
    p.add_argument("--lora_dir", type=str, required=True)
    p.add_argument("--lora_prefix", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--eval_prompts", type=str, required=True)
    p.add_argument("--baseline_prompts", type=str, default=None)
    p.add_argument("--epochs", type=int, nargs="+", default=[10, 20])
    p.add_argument("--weights", type=float, nargs="+", default=[0.8, 1.0, 1.2])
    # 5seed 模式专用参数
    p.add_argument("--target_epoch", type=int, default=20)
    p.add_argument("--target_weight", type=float, default=1.0)
    # 推理超参（Anima 推荐默认值）
    p.add_argument("--infer_batch_size", type=int, default=2)
    p.add_argument("--infer_steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=4.5)
    p.add_argument("--flow_shift", type=float, default=5.0)
    p.add_argument("--height", type=int, default=1216)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--negative_prompt", type=str, default="")
    p.add_argument("--lora_apply_mode", choices=["merge", "hook"], default="merge")
    p.add_argument("--skip_baseline", action="store_true", default=False)
    p.add_argument("--also_trigger_base", action="store_true", default=False, help="额外用同 prompt (含触发词) 跑 w=0.0 底模对照，剥离 token 构图漂移；提供 --fast_prompts 时作用于快验 prompt")
    p.add_argument("--fast_prompts", type=str, default=None, help="合并评测：与完整评测同一常驻进程先跑的快速验收 prompt 文件")
    p.add_argument("--fast_output_dir", type=str, default=None, help="合并评测：快速验收输出目录（提供 --fast_prompts 时必填）")
    p.add_argument("--fast_weights", type=float, nargs="+", default=[1.0], help="合并评测：快速验收使用的 LoRA 权重系数")
    p.add_argument("--seed5_prompts", type=str, default=None, help="合并评测：同一常驻进程追加的 5-seed 评测 prompt 文件（如 eval_prompts_5seed.txt）")
    p.add_argument("--seed5_baseline_prompts", type=str, default=None, help="合并评测：5-seed 无触发词基线 prompt 文件")
    p.add_argument("--seed5_output_dir", type=str, default=None, help="合并评测：5-seed 输出目录（提供 --seed5_prompts 时必填）")
    p.add_argument("--seed5_epoch", type=int, default=20, help="合并评测：5-seed 使用的 LoRA 检查点 epoch")
    p.add_argument("--seed5_weight", type=float, default=1.0, help="合并评测：5-seed 使用的 LoRA 权重系数")
    return p.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()

    sd_dir = Path(args.sd_scripts_dir).resolve()
    if not sd_dir.is_dir():
        raise FileNotFoundError(f"sd-scripts 目录不存在: {sd_dir}")
    sys.path.insert(0, str(sd_dir))

    from diffusers.utils.torch_utils import randn_tensor
    from library import (
        anima_models,
        anima_train_utils,
        anima_utils,
        hunyuan_image_utils,
        strategy_anima,
        strategy_base,
    )
    from library.device_utils import clean_memory_on_device

    sd_modules = {
        "randn_tensor": randn_tensor,
        "anima_models": anima_models,
        "anima_train_utils": anima_train_utils,
        "anima_utils": anima_utils,
        "hunyuan_image_utils": hunyuan_image_utils,
        "strategy_anima": strategy_anima,
        "strategy_base": strategy_base,
        "clean_memory_on_device": clean_memory_on_device,
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.output_dir)
    lora_dir = Path(args.lora_dir)

    # 1. 解析 prompt 列表
    eval_items = parse_prompt_file(
        Path(args.eval_prompts),
        args.negative_prompt,
        args.height,
        args.width,
        args.infer_steps,
        args.guidance_scale,
        args.flow_shift,
    )
    fast_items: List[PromptItem] = []
    fast_out_root: Optional[Path] = None
    if args.mode == "grid" and args.fast_prompts:
        if not args.fast_output_dir:
            raise ValueError("提供 --fast_prompts 时必须同时提供 --fast_output_dir")
        fast_out_root = Path(args.fast_output_dir)
        fast_items = parse_prompt_file(
            Path(args.fast_prompts),
            args.negative_prompt,
            args.height,
            args.width,
            args.infer_steps,
            args.guidance_scale,
            args.flow_shift,
        )

    baseline_items: List[PromptItem] = []
    if args.mode == "grid" and not args.skip_baseline:
        if not args.baseline_prompts:
            raise ValueError("grid 模式下必须提供 --baseline_prompts（除非指定 --skip_baseline）")
        baseline_items = parse_prompt_file(
            Path(args.baseline_prompts),
            args.negative_prompt,
            args.height,
            args.width,
            args.infer_steps,
            args.guidance_scale,
            args.flow_shift,
        )
    elif args.mode == "5seed":
        if args.baseline_prompts:
            baseline_items = parse_prompt_file(
                Path(args.baseline_prompts),
                args.negative_prompt,
                args.height,
                args.width,
                args.infer_steps,
                args.guidance_scale,
                args.flow_shift,
            )
        else:
            logger.warning("5seed 模式未传 --baseline_prompts，将退回使用 eval_prompts 跑 base 组")
            baseline_items = eval_items

    seed5_items: List[PromptItem] = []
    seed5_baseline_items: List[PromptItem] = []
    seed5_out_root: Optional[Path] = None
    if args.mode == "grid" and args.seed5_prompts:
        if not args.seed5_output_dir:
            raise ValueError("提供 --seed5_prompts 时必须同时提供 --seed5_output_dir")
        seed5_out_root = Path(args.seed5_output_dir)
        seed5_items = parse_prompt_file(
            Path(args.seed5_prompts),
            args.negative_prompt,
            args.height,
            args.width,
            args.infer_steps,
            args.guidance_scale,
            args.flow_shift,
        )
        if args.seed5_baseline_prompts:
            seed5_baseline_items = parse_prompt_file(
                Path(args.seed5_baseline_prompts),
                args.negative_prompt,
                args.height,
                args.width,
                args.infer_steps,
                args.guidance_scale,
                args.flow_shift,
            )
        else:
            logger.warning("合并 5-seed 未传 --seed5_baseline_prompts，将退回使用 --seed5_prompts 跑 base 组")
            seed5_baseline_items = seed5_items

    def prompt_set_complete(items: List[PromptItem], directory: Path) -> bool:
        return all(
            (directory / f"p{it.index:02d}_seed{it.seed}.png").is_file()
            for it in items
        )

    def sync_fast_trigger_baseline_copy() -> None:
        """快验同 prompt w=0 对照生成在 epoch_00_trigger_base，同步一份到 epoch_00_baseline 供拼图。"""
        if not (fast_out_root and fast_items and args.also_trigger_base):
            return
        trigger_dir = fast_out_root / "epoch_00_trigger_base"
        baseline_dir = fast_out_root / "epoch_00_baseline"
        if not prompt_set_complete(fast_items, trigger_dir):
            return
        baseline_dir.mkdir(parents=True, exist_ok=True)
        for it in fast_items:
            name = f"p{it.index:02d}_seed{it.seed}.png"
            src = trigger_dir / name
            dst = baseline_dir / name
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)

    def all_done_check() -> bool:
        if args.mode == "grid":
            if baseline_items and not prompt_set_complete(
                baseline_items, out_root / "epoch_00_baseline"
            ):
                return False
            if args.also_trigger_base and not fast_items:
                if not prompt_set_complete(eval_items, out_root / "epoch_00_trigger_base"):
                    return False
            if fast_items and fast_out_root is not None:
                if args.also_trigger_base:
                    if not prompt_set_complete(fast_items, fast_out_root / "epoch_00_trigger_base"):
                        return False
                    if not prompt_set_complete(fast_items, fast_out_root / "epoch_00_baseline"):
                        return False
                for ep in args.epochs:
                    for w in args.fast_weights:
                        if not prompt_set_complete(
                            fast_items,
                            fast_out_root / f"epoch_{ep:02d}" / f"w_{w:.1f}",
                        ):
                            return False
            for ep in args.epochs:
                for w in args.weights:
                    if not prompt_set_complete(
                        eval_items,
                        out_root / f"epoch_{ep:02d}" / f"w_{w:.1f}",
                    ):
                        return False
            if seed5_items and seed5_out_root is not None:
                if not prompt_set_complete(
                    seed5_baseline_items, seed5_out_root / "base"
                ):
                    return False
                if not prompt_set_complete(
                    seed5_items,
                    seed5_out_root
                    / f"lora_ep{args.seed5_epoch:02d}_w{args.seed5_weight:.1f}",
                ):
                    return False
            return True
        else:
            b_dir = out_root / "base"
            l_dir = out_root / f"lora_ep{args.target_epoch:02d}_w{args.target_weight:.1f}"
            for it in baseline_items:
                if not (b_dir / f"p{it.index:02d}_seed{it.seed}.png").is_file():
                    return False
            for it in eval_items:
                if not (l_dir / f"p{it.index:02d}_seed{it.seed}.png").is_file():
                    return False
            return True

    sync_fast_trigger_baseline_copy()
    if all_done_check():
        logger.info("所有目标图片均已存在，零加载直接退出: %s", out_root)
        return

    # 2. 一次性常驻加载 DiT (BF16) + 2D VAE (BF16)
    logger.info("常驻加载 Anima DiT (%s) 到 %s (BF16)...", args.dit, device)
    anima = anima_utils.load_anima_model(
        device,
        args.dit,
        args.attn_mode,
        True,
        device,
        torch.bfloat16,
        False,
        lora_weights_list=None,
        lora_multipliers=None,
    )
    anima.to(device=device, dtype=torch.bfloat16)
    anima.eval().requires_grad_(False)

    logger.info("常驻加载 2D Qwen-Image VAE (%s) 到 %s (BF16)...", args.vae, device)
    vae_args = SimpleNamespace(
        vae=args.vae,
        vae_chunk_size=None,
        vae_disable_cache=True,
        qwen_image_vae_2d=True,
    )
    vae = anima_train_utils.load_qwen_image_vae(vae_args, device=device, disable_mmap=True)
    vae.to(device=device, dtype=torch.bfloat16)
    vae.eval().requires_grad_(False)

    # 3. 一次性文本编码并释放 Qwen3 TE
    unique_texts = sorted(
        set(
            [it.prompt for it in eval_items]
            + [it.negative_prompt for it in eval_items]
            + [it.prompt for it in fast_items]
            + [it.negative_prompt for it in fast_items]
            + [it.prompt for it in baseline_items]
            + [it.negative_prompt for it in baseline_items]
            + [it.prompt for it in seed5_items]
            + [it.negative_prompt for it in seed5_items]
            + [it.prompt for it in seed5_baseline_items]
            + [it.negative_prompt for it in seed5_baseline_items]
        )
    )
    text_cache = precompute_all_text_embeds(
        unique_texts, args.text_encoder, anima, device, sd_modules
    )

    swapper = AnimaLoRAHotSwapper(anima, device=device, mode=args.lora_apply_mode)
    total_gen, total_skip = 0, 0

    # 4. 执行评测主循环
    if args.mode == "grid":
        # 4.1 快验：先出同 prompt w=0 净底模对照，图落盘后可立即看到
        if fast_items and fast_out_root is not None and args.also_trigger_base:
            logger.info(
                "--- [fast] 生成同 Prompt 净底模对照 (epoch_00_trigger_base, w=0.0, %d 张) ---",
                len(fast_items),
            )
            g, s = run_prompt_set(
                fast_items,
                fast_out_root / "epoch_00_trigger_base",
                args.infer_batch_size,
                anima,
                vae,
                text_cache,
                device,
                sd_modules,
                {"epoch": "0", "lora_weight": "0.0", "control": "same_prompt_w0"},
            )
            total_gen += g
            total_skip += s
            sync_fast_trigger_baseline_copy()

        if baseline_items:
            logger.info("--- 生成 Baseline (epoch_00_baseline, %d 张) ---", len(baseline_items))
            g, s = run_prompt_set(
                baseline_items,
                out_root / "epoch_00_baseline",
                args.infer_batch_size,
                anima,
                vae,
                text_cache,
                device,
                sd_modules,
                {"epoch": "0", "lora_weight": "0.0"},
            )
            total_gen += g
            total_skip += s
        if args.also_trigger_base and not fast_items:
            logger.info("--- 生成同 Prompt 净底模对照 (epoch_00_trigger_base, w=0.0, %d 张) ---", len(eval_items))
            g, s = run_prompt_set(
                eval_items,
                out_root / "epoch_00_trigger_base",
                args.infer_batch_size,
                anima,
                vae,
                text_cache,
                device,
                sd_modules,
                {"epoch": "0", "lora_weight": "0.0", "control": "same_prompt_w0"},
            )
            total_gen += g
            total_skip += s

        # 4.2 合并 5-seed 无触发词 Base 组（复用同一常驻 DiT/VAE 与文本缓存）
        if seed5_items and seed5_out_root is not None:
            logger.info(
                "--- [5-seed] 生成无触发词 Base 组 (%d 张) ---",
                len(seed5_baseline_items),
            )
            g, s = run_prompt_set(
                seed5_baseline_items,
                seed5_out_root / "base",
                args.infer_batch_size,
                anima,
                vae,
                text_cache,
                device,
                sd_modules,
                {"mode": "5seed_base", "epoch": "0", "lora_weight": "0.0"},
            )
            total_gen += g
            total_skip += s

        for ep in args.epochs:
            lora_file = lora_dir / f"{args.lora_prefix}-{ep:06d}.safetensors"
            if not lora_file.is_file():
                logger.warning("跳过缺失的 epoch %02d 权重: %s", ep, lora_file)
                continue

            full_pending = any(
                not prompt_set_complete(
                    eval_items,
                    out_root / f"epoch_{ep:02d}" / f"w_{w:.1f}",
                )
                for w in args.weights
            )
            fast_pending = bool(
                fast_items
                and fast_out_root is not None
                and any(
                    not prompt_set_complete(
                        fast_items,
                        fast_out_root / f"epoch_{ep:02d}" / f"w_{w:.1f}",
                    )
                    for w in args.fast_weights
                )
            )
            seed5_pending = bool(
                seed5_items
                and seed5_out_root is not None
                and ep == args.seed5_epoch
                and not prompt_set_complete(
                    seed5_items,
                    seed5_out_root
                    / f"lora_ep{ep:02d}_w{args.seed5_weight:.1f}",
                )
            )
            if not full_pending and not fast_pending and not seed5_pending:
                logger.info("Epoch %02d 快验/完整/5-seed 权重目录均已完整，跳过加载 LoRA", ep)
                total_skip += len(args.weights) * len(eval_items)
                total_skip += len(args.fast_weights) * len(fast_items)
                if ep == args.seed5_epoch:
                    total_skip += len(seed5_items)
                continue

            # 同一个 epoch 的 LoRA 只加载/热载一次：快验、完整评测与 5-seed 共用这份常驻低秩因子
            swapper.load_lora(lora_file)
            if fast_pending and fast_out_root is not None:
                logger.info(
                    "--- [fast] epoch %02d 权重 %s (%d 张) ---",
                    ep,
                    " ".join(f"{w:.1f}" for w in args.fast_weights),
                    len(fast_items),
                )
                for w in args.fast_weights:
                    w_dir = fast_out_root / f"epoch_{ep:02d}" / f"w_{w:.1f}"
                    swapper.set_multiplier(w)
                    g, s = run_prompt_set(
                        fast_items,
                        w_dir,
                        args.infer_batch_size,
                        anima,
                        vae,
                        text_cache,
                        device,
                        sd_modules,
                        {"epoch": str(ep), "lora_weight": f"{w:.1f}", "lora_file": lora_file.name},
                    )
                    total_gen += g
                    total_skip += s

            if full_pending:
                for w in args.weights:
                    w_dir = out_root / f"epoch_{ep:02d}" / f"w_{w:.1f}"
                    swapper.set_multiplier(w)
                    g, s = run_prompt_set(
                        eval_items,
                        w_dir,
                        args.infer_batch_size,
                        anima,
                        vae,
                        text_cache,
                        device,
                        sd_modules,
                        {"epoch": str(ep), "lora_weight": f"{w:.1f}", "lora_file": lora_file.name},
                    )
                    total_gen += g
                    total_skip += s

            if seed5_pending and seed5_out_root is not None:
                swapper.set_multiplier(args.seed5_weight)
                logger.info(
                    "--- [5-seed] 生成 LoRA 组 (epoch=%02d, w=%.1f, %d 张) ---",
                    ep,
                    args.seed5_weight,
                    len(seed5_items),
                )
                g, s = run_prompt_set(
                    seed5_items,
                    seed5_out_root
                    / f"lora_ep{ep:02d}_w{args.seed5_weight:.1f}",
                    args.infer_batch_size,
                    anima,
                    vae,
                    text_cache,
                    device,
                    sd_modules,
                    {
                        "mode": "5seed_lora",
                        "epoch": str(ep),
                        "lora_weight": f"{args.seed5_weight:.1f}",
                        "lora_file": lora_file.name,
                    },
                )
                total_gen += g
                total_skip += s

        if (
            seed5_items
            and seed5_out_root is not None
            and args.seed5_epoch not in args.epochs
        ):
            seed5_lora_dir = (
                seed5_out_root
                / f"lora_ep{args.seed5_epoch:02d}_w{args.seed5_weight:.1f}"
            )
            if not prompt_set_complete(seed5_items, seed5_lora_dir):
                lora_file = (
                    lora_dir
                    / f"{args.lora_prefix}-{args.seed5_epoch:06d}.safetensors"
                )
                if lora_file.is_file():
                    swapper.load_lora(lora_file)
                    swapper.set_multiplier(args.seed5_weight)
                    g, s = run_prompt_set(
                        seed5_items,
                        seed5_lora_dir,
                        args.infer_batch_size,
                        anima,
                        vae,
                        text_cache,
                        device,
                        sd_modules,
                        {
                            "mode": "5seed_lora",
                            "epoch": str(args.seed5_epoch),
                            "lora_weight": f"{args.seed5_weight:.1f}",
                            "lora_file": lora_file.name,
                        },
                    )
                    total_gen += g
                    total_skip += s
                else:
                    logger.warning(
                        "跳过缺失的 5-seed epoch %02d 权重: %s",
                        args.seed5_epoch,
                        lora_file,
                    )
        swapper.unload()

    else:
        logger.info("--- [5-seed] 生成无触发词 Base 组 (%d 张) ---", len(baseline_items))
        g, s = run_prompt_set(
            baseline_items,
            out_root / "base",
            args.infer_batch_size,
            anima,
            vae,
            text_cache,
            device,
            sd_modules,
            {"mode": "5seed_base", "epoch": "0", "lora_weight": "0.0"},
        )
        total_gen += g
        total_skip += s

        lora_file = lora_dir / f"{args.lora_prefix}-{args.target_epoch:06d}.safetensors"
        if not lora_file.is_file():
            raise FileNotFoundError(f"找不到目标 epoch 权重: {lora_file}")
        swapper.load_lora(lora_file)
        swapper.set_multiplier(args.target_weight)

        logger.info(
            "--- [5-seed] 生成 LoRA 组 (epoch=%02d, w=%.1f, %d 张) ---",
            args.target_epoch,
            args.target_weight,
            len(eval_items),
        )
        g, s = run_prompt_set(
            eval_items,
            out_root / f"lora_ep{args.target_epoch:02d}_w{args.target_weight:.1f}",
            args.infer_batch_size,
            anima,
            vae,
            text_cache,
            device,
            sd_modules,
            {
                "mode": "5seed_lora",
                "epoch": str(args.target_epoch),
                "lora_weight": f"{args.target_weight:.1f}",
                "lora_file": lora_file.name,
            },
        )
        total_gen += g
        total_skip += s
        swapper.unload()

    elapsed = time.perf_counter() - t_start
    logger.info(
        "=== 常驻评测完成 | 新生成: %d | 跳过: %d | 总耗时: %.1fs ===",
        total_gen,
        total_skip,
        elapsed,
    )


if __name__ == "__main__":
    main()
