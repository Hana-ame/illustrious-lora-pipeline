#!/usr/bin/env python3
"""
resident_eval.py — 单进程全显存常驻 Anima LoRA 评测器

核心机制（阶段 B）：
1. 文本编码只算 1 次：启动时加载 Qwen3-0.6B TE，一次性把所有 eval_prompts、
   eval_baseline_prompts 与 negative_prompt 的 cross-attention embedding 全部
   编码并缓存到 CPU 内存，随即彻底卸载释放 TE（496 张图零重复文本编码）。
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
- --mode grid  : 常规评测（epoch_00_baseline 16 张 + epoch 1..10 × 0.8/1.0/1.2 = 496 张）
- --mode 5seed : 独立 5-seed 评测（60 组无触发词 base vs 指定 epoch/weight LoRA = 120 张）
"""
import argparse
import gc
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Tuple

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
    全显存常驻、零漂移、纯显存切换的 Anima DiT LoRA 热切器。
    支持两种模式：
      - merge: 评测开始前一次性将全部待用 epoch 的 LoRA 低秩因子预加载进 GPU 显存
               (r64 每份约 175MB，10 份约 1.75GB)，并首次命中目标层时把干净原始权重
               备份也常驻 GPU 显存 (r64 280 层约 3.36GB)；之后切 epoch / 权重系数全部在
               GPU 显存内完成，不再读磁盘、不再逐层 .to(cuda)、不产生 CPU<->GPU 搬运。
               前向零 hook 开销、零 BF16 漂移。
      - hook : 预加载到显存的低秩因子通过 PyTorch forward hook 动态叠加，不修改原权重，
               也不需要在 GPU 备份干净权重（切换 epoch 仅换 hook 引用的显存张量）。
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

        # 干净原始权重备份（仅备份实际被 LoRA 修改过的层，常驻 GPU 显存）
        self.clean_backups: Dict[str, torch.Tensor] = {}
        # 全部待用 LoRA 的显存预加载缓存: path -> {layer_key: (down, up, scale)}
        self.lora_cache: Dict[Path, Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]] = {}
        # 当前激活 epoch 的低秩因子视图（直接引用 lora_cache 里的 GPU 张量，不复制）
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
                    backup = self.clean_backups.get(key)
                    if backup is not None:
                        mod.weight.data.copy_(backup)
        else:
            for h in self.hooks:
                h.remove()
            self.hooks.clear()

        self.active_factors.clear()
        self.current_multiplier = 0.0
        self.current_lora_path = None
        # 不清理 self.lora_cache：预加载的 LoRA 低秩因子继续常驻显存

    def _load_factors_to_gpu(
        self, lora_path: Path
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]:
        """从磁盘读取一份 LoRA，匹配 DiT 层并把低秩因子一次性搬到 GPU 显存常驻。"""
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

        factors: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
        with torch.no_grad():
            for prefix, parts in grouped.items():
                if "down" not in parts or "up" not in parts:
                    continue
                resolved = self._resolve_module(prefix)
                if resolved is None:
                    continue
                key, mod = resolved
                down = parts["down"].to(device=self.device, dtype=torch.bfloat16).contiguous()
                up = parts["up"].to(device=self.device, dtype=torch.bfloat16).contiguous()
                rank = down.shape[0]
                alpha = float(parts["alpha"].item()) if "alpha" in parts else float(rank)
                scale = alpha / float(rank)

                if self.mode == "merge" and key not in self.clean_backups:
                    # 干净原始权重常驻 GPU 显存（r64 280 层约 3.36GB），不再放 CPU 来回搬运
                    self.clean_backups[key] = mod.weight.data.detach().clone()

                factors[key] = (down, up, scale)

        if not factors:
            raise RuntimeError(
                f"LoRA {lora_path} 未匹配到任何 Anima DiT 层！请检查权重格式是否为 networks.lora_anima。"
            )
        return factors

    def preload_loras(self, lora_paths: Iterable[Path]) -> int:
        """一次性把全部待用 LoRA 文件加载进 GPU 显存并常驻；之后切 epoch 不再读盘。"""
        todo: List[Path] = []
        seen = set()
        for path in lora_paths:
            lp = Path(path)
            if lp not in seen:
                seen.add(lp)
                todo.append(lp)
        todo = [lp for lp in todo if lp not in self.lora_cache]
        if not todo:
            logger.info("LoRA 显存缓存已就绪，跳过重复预加载 (%d 份已常驻)", len(self.lora_cache))
            return 0

        t0 = time.perf_counter()
        for lp in todo:
            t1 = time.perf_counter()
            factors = self._load_factors_to_gpu(lp)
            self.lora_cache[lp] = factors
            logger.info(
                "LoRA 预加载进显存: %s (匹配 %d 层, 耗时 %.2fs)",
                lp.name,
                len(factors),
                time.perf_counter() - t1,
            )

        elapsed = time.perf_counter() - t0
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            logger.info(
                "全部 LoRA 预加载完成: %d 份常驻 GPU 显存 (新增 %d 份, 耗时 %.2fs, 当前 GPU 已分配 %.0f MiB)",
                len(self.lora_cache),
                len(todo),
                elapsed,
                vram_mb,
            )
        else:
            logger.info(
                "全部 LoRA 预加载完成: %d 份常驻显存 (新增 %d 份, 耗时 %.2fs)",
                len(self.lora_cache),
                len(todo),
                elapsed,
            )
        return len(todo)

    def load_lora(self, lora_path: Path) -> int:
        t0 = time.perf_counter()
        lora_path = Path(lora_path)
        if lora_path not in self.lora_cache:
            # 兼容单独调用：先恢复当前干净权重，再把这一个 LoRA 预加载进显存
            if self.active_factors:
                self.unload()
            self.preload_loras([lora_path])

        factors = self.lora_cache[lora_path]

        if self.mode == "merge":
            # 纯 GPU->GPU 恢复干净权重（为下一轮 set_multiplier 做准备；无磁盘/CPU 搬运）
            restore_keys = set(self.active_factors.keys()) | set(factors.keys())
            with torch.no_grad():
                for key in restore_keys:
                    mod = self.module_map[key]
                    backup = self.clean_backups.get(key)
                    if backup is not None:
                        mod.weight.data.copy_(backup)
        else:
            for h in self.hooks:
                h.remove()
            self.hooks.clear()

        self.active_factors = factors
        self.current_multiplier = 0.0
        self.current_lora_path = lora_path

        if self.mode == "hook":
            self._register_hooks()

        logger.info(
            "热切 LoRA 完成(显存缓存): %s (匹配 %d 层, 从显存加载, 耗时 %.3fs)",
            lora_path.name,
            len(factors),
            time.perf_counter() - t0,
        )
        return len(factors)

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
                    base = self.clean_backups[key]  # 已常驻 GPU 显存 bf16，无需 H2D 拷贝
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
        gkey = (it.height, it.width, it.infer_steps, it.guidance_scale, it.flow_shift, it.prompt)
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


def expand_multi_seed(
    items: List[PromptItem],
    seeds_per_prompt: int,
    seed_base: int,
) -> List[PromptItem]:
    """将单份 prompt 列表按每条 seeds_per_prompt 展开为多-seed 列表（不写冗余笛卡尔文本文件）"""
    if seeds_per_prompt <= 1:
        return items
    expanded: List[PromptItem] = []
    for it in items:
        base = seed_base + (it.index - 1) * 10
        for offset in range(1, seeds_per_prompt + 1):
            expanded.append(
                PromptItem(
                    index=it.index,
                    prompt=it.prompt,
                    negative_prompt=it.negative_prompt,
                    seed=base + offset,
                    height=it.height,
                    width=it.width,
                    infer_steps=it.infer_steps,
                    guidance_scale=it.guidance_scale,
                    flow_shift=it.flow_shift,
                )
            )
    return expanded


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
    p.add_argument("--epochs", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--weights", type=float, nargs="+", default=[0.8, 1.0, 1.2])
    # 5seed 模式专用参数
    p.add_argument("--target_epoch", type=int, default=10)
    p.add_argument("--target_weight", type=float, default=1.0)
    p.add_argument("--seeds_per_prompt", type=int, default=5, help="5seed 模式每条 prompt 展开的 seed 数")
    p.add_argument("--seed_base", type=int, default=3100, help="5seed 模式起始 seed 基准值")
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
            baseline_items = list(eval_items)
        eval_items = expand_multi_seed(eval_items, args.seeds_per_prompt, args.seed_base)
        baseline_items = expand_multi_seed(baseline_items, args.seeds_per_prompt, args.seed_base)

    def all_done_check() -> bool:
        if args.mode == "grid":
            if baseline_items:
                b_dir = out_root / "epoch_00_baseline"
                for it in baseline_items:
                    if not (b_dir / f"p{it.index:02d}_seed{it.seed}.png").is_file():
                        return False
            for ep in args.epochs:
                for w in args.weights:
                    w_dir = out_root / f"epoch_{ep:02d}" / f"w_{w:.1f}"
                    for it in eval_items:
                        if not (w_dir / f"p{it.index:02d}_seed{it.seed}.png").is_file():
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
            + [it.prompt for it in baseline_items]
            + [it.negative_prompt for it in baseline_items]
        )
    )
    text_cache = precompute_all_text_embeds(
        unique_texts, args.text_encoder, anima, device, sd_modules
    )

    swapper = AnimaLoRAHotSwapper(anima, device=device, mode=args.lora_apply_mode)
    total_gen, total_skip = 0, 0

    # 4. 执行评测主循环
    if args.mode == "grid":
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

        lora_files_by_epoch: Dict[int, Path] = {}
        for ep in args.epochs:
            lora_file = lora_dir / f"{args.lora_prefix}-{ep:06d}.safetensors"
            if lora_file.is_file():
                lora_files_by_epoch[ep] = lora_file
            else:
                logger.warning("跳过缺失的 epoch %02d 权重: %s", ep, lora_file)

        pending_epochs: List[Tuple[int, Path]] = []
        for ep in args.epochs:
            lora_file = lora_files_by_epoch.get(ep)
            if lora_file is None:
                continue
            ep_pending = False
            for w in args.weights:
                w_dir = out_root / f"epoch_{ep:02d}" / f"w_{w:.1f}"
                if any(
                    not (w_dir / f"p{it.index:02d}_seed{it.seed}.png").is_file()
                    for it in eval_items
                ):
                    ep_pending = True
                    break
            if not ep_pending:
                logger.info("Epoch %02d 全部权重目录已完整，跳过加载 LoRA", ep)
                total_skip += len(args.weights) * len(eval_items)
                continue
            pending_epochs.append((ep, lora_file))

        if pending_epochs:
            # 先把全部待评测 epoch 的 LoRA 一次性预加载进 GPU 显存并常驻
            swapper.preload_loras([lf for _, lf in pending_epochs])

        for ep, lora_file in pending_epochs:
            swapper.load_lora(lora_file)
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
        swapper.preload_loras([lora_file])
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
