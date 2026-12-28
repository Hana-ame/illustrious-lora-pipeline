#!/usr/bin/env python3
"""
独立磁盘缓存构建器：复用上游 kohya-ss/sd-scripts 的 library 模块，
一次性为 dataset.toml 中的全部图片构建 latent + Qwen3 TE 磁盘 .npz 缓存，
不魔改上游训练脚本，不进入训练循环。
"""
import argparse
import gc
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-build Anima latent + TE disk cache (.npz)")
    p.add_argument("--sd_scripts_dir", type=str, required=True)
    p.add_argument("--dataset_config", type=str, required=True)
    p.add_argument("--vae", type=str, required=True)
    p.add_argument("--qwen3", type=str, required=True)
    p.add_argument("--t5_tokenizer_path", type=str, default=None)
    p.add_argument("--qwen3_max_token_length", type=int, default=512)
    p.add_argument("--t5_max_token_length", type=int, default=512)
    p.add_argument("--vae_batch_size", type=int, default=4)
    p.add_argument("--te_batch_size", type=int, default=8)
    p.add_argument("--qwen_image_vae_2d", action="store_true", default=True)
    p.add_argument("--force", action="store_true", default=False, help="强制清理旧 .npz 并重建全部缓存")
    return p.parse_args()


def clear_existing_npz(dataset_group) -> int:
    removed = 0
    seen_dirs = set()
    for ds in getattr(dataset_group, "datasets", []):
        for subset in getattr(ds, "subsets", []):
            img_dir = getattr(subset, "image_dir", None)
            if img_dir and img_dir not in seen_dirs:
                seen_dirs.add(img_dir)
                for npz in Path(img_dir).glob("*_anima*.npz"):
                    npz.unlink(missing_ok=True)
                    removed += 1
    return removed


def build_upstream_default_args(args: argparse.Namespace) -> argparse.Namespace:
    """复用上游 anima_train_network.setup_parser() 拿到完整默认 Namespace，防版本字段缺漏"""
    import anima_train_network

    ns = anima_train_network.setup_parser().parse_args([])
    overrides = {
        "dataset_config": args.dataset_config,
        "debug_dataset": False,
        "cache_latents": True,
        "cache_latents_to_disk": True,
        "cache_text_encoder_outputs": True,
        "cache_text_encoder_outputs_to_disk": True,
        "skip_cache_check": False,
        "vae_batch_size": args.vae_batch_size,
        "max_data_loader_n_workers": 2,
        "persistent_data_loader_workers": True,
        "seed": 42,
        "vae": args.vae,
        "vae_chunk_size": None,
        "vae_disable_cache": True,
        "qwen_image_vae_2d": args.qwen_image_vae_2d,
        "qwen3": args.qwen3,
        "t5_tokenizer_path": args.t5_tokenizer_path,
        "qwen3_max_token_length": args.qwen3_max_token_length,
        "t5_max_token_length": args.t5_max_token_length,
    }
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def main() -> None:
    args = parse_args()
    sd_dir = Path(args.sd_scripts_dir).resolve()
    if not sd_dir.is_dir():
        raise FileNotFoundError(f"sd-scripts 目录不存在: {sd_dir}")
    sys.path.insert(0, str(sd_dir))

    from library import (
        anima_train_utils,
        anima_utils,
        config_util,
        strategy_anima,
        strategy_base,
    )
    from library.device_utils import clean_memory_on_device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dummy_accelerator = SimpleNamespace(
        num_processes=1,
        process_index=0,
        is_main_process=True,
        device=device,
        wait_for_everyone=lambda: None,
    )

    # 1. 构建与 anima_train_network.py 完全一致的 DatasetGroup（完整默认参数）
    user_config = config_util.load_user_config(args.dataset_config)
    blueprint_gen = config_util.BlueprintGenerator(config_util.ConfigSanitizer(True, True, False, True))
    upstream_args = build_upstream_default_args(args)
    blueprint = blueprint_gen.generate(user_config, upstream_args)
    dataset_group, _ = config_util.generate_dataset_group_by_blueprint(blueprint.dataset_group)

    if args.force:
        n_rm = clear_existing_npz(dataset_group)
        print(f"[Cache] --force 已清理旧缓存文件: {n_rm} 个")

    # 2. 注册 Anima 官方策略
    tokenize_strategy = strategy_anima.AnimaTokenizeStrategy(
        qwen3_path=args.qwen3,
        t5_tokenizer_path=args.t5_tokenizer_path,
        qwen3_max_length=args.qwen3_max_token_length,
        t5_max_length=args.t5_max_token_length,
    )
    strategy_base.TokenizeStrategy.set_strategy(tokenize_strategy)

    encoding_strategy = strategy_anima.AnimaTextEncodingStrategy()
    strategy_base.TextEncodingStrategy.set_strategy(encoding_strategy)

    latents_caching_strategy = strategy_anima.AnimaLatentsCachingStrategy(
        cache_to_disk=True,
        batch_size=args.vae_batch_size,
        skip_disk_cache_validity_check=False,
    )
    strategy_base.LatentsCachingStrategy.set_strategy(latents_caching_strategy)

    te_caching_strategy = strategy_anima.AnimaTextEncoderOutputsCachingStrategy(
        cache_to_disk=True,
        batch_size=args.te_batch_size,
        skip_disk_cache_validity_check=False,
    )
    strategy_base.TextEncoderOutputsCachingStrategy.set_strategy(te_caching_strategy)

    # 3. 阶段 1：加载 2D Qwen-Image VAE，缓存全部 Latents 到磁盘后立即释放
    print("[Cache 1/2] 加载 Qwen-Image VAE (2D) 并缓存 Latents 到磁盘...")
    vae = anima_train_utils.load_qwen_image_vae(upstream_args, device=device, disable_mmap=True)
    vae.to(device, dtype=torch.bfloat16)
    vae.eval()
    with torch.no_grad():
        dataset_group.new_cache_latents(vae, accelerator=dummy_accelerator)
    del vae
    gc.collect()
    clean_memory_on_device(device)
    print("[Cache 1/2] Latent 磁盘缓存完成。")

    # 4. 阶段 2：加载 Qwen3-0.6B TE，缓存全部 Text Encoder Outputs 到磁盘后立即释放
    print("[Cache 2/2] 加载 Qwen3-0.6B Text Encoder 并缓存文本特征到磁盘...")
    text_encoder, _ = anima_utils.load_qwen3_text_encoder(
        args.qwen3, dtype=torch.bfloat16, device=device
    )
    text_encoder.eval()
    with torch.no_grad():
        dataset_group.new_cache_text_encoder_outputs([text_encoder], accelerator=dummy_accelerator)
    del text_encoder
    gc.collect()
    clean_memory_on_device(device)
    print("[Cache 2/2] Text Encoder 磁盘缓存完成。")


if __name__ == "__main__":
    main()
