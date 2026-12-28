---
base_model: circlestone-labs/Anima
pipeline_tag: text-to-image
tags:
  - lora
  - text-to-image
  - anima
  - style-lora
  - safetensors
license: other
license_name: circlestone-labs-non-commercial-license
license_link: https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md
---

# Tsukiyo Style — Anima LoRA

LoRA adapters for **Anima-Base v1.0** (`circlestone-labs/Anima`), trained with kohya-ss/sd-scripts (`anima_train_network.py`, `networks.lora_anima`).

The adapters capture the `tsukiyo_style` artist style from a 435-image training set and are provided as BF16 safetensors checkpoints.

## Files

| Directory | Rank | Alpha | Checkpoints | Approx. size each |
| --- | --- | --- | --- | --- |
| `rank_32/` | 32 | 32 | `tsukiyo_style_anima_v1_r32.safetensors` + `tsukiyo_style_anima_v1_r32-000001.safetensors` … `-000010.safetensors` | 88 MiB |
| `rank_64/` | 64 | 64 | `tsukiyo_style_anima_v1_r64.safetensors` + `tsukiyo_style_anima_v1_r64-000001.safetensors` … `-000010.safetensors` | 176 MiB |

- The unnumbered file is the final epoch checkpoint; the `-000001` … `-000010` files are per-epoch snapshots.
- For both ranks, alpha equals rank (LoRA scale 1.0).

## Samples

Evaluation sheets in `samples/` (12 fixed prompts; weights 0.8 / 1.0 / 1.2; 832×1216 or 1216×832, 30 steps, CFG 4.5, flow shift 5.0):

| File | Content |
| --- | --- |
| `samples/rank_32_epoch_00-10_compare.jpg` | rank 32, epoch 0 (baseline) – 10 comparison |
| `samples/rank_64_epoch_00-10_compare.jpg` | rank 64, epoch 0 (baseline) – 10 comparison |
| `samples/rank_32_epoch_10_weight_sweep.jpg` | rank 32, epoch 10 weight sweep |
| `samples/rank_64_epoch_10_weight_sweep.jpg` | rank 64, epoch 10 weight sweep |

![rank_32 epoch 0-10 compare](samples/rank_32_epoch_00-10_compare.jpg)

## Training summary

- **Base model**: Anima-Base v1.0 (`circlestone-labs/Anima`)
- **Text encoder**: `qwen_3_06b_base.safetensors`
- **VAE**: `qwen_image_vae.safetensors`
- **Dataset**: 435 images captioned with WD14 EVA02-Large v3 general tags; every caption begins with the trigger token `tsukiyo_style`
- **Training resolution**: 1024 (buckets 512–1536, step 64), batch size 1
- **Ranks trained**: 32 and 64
- **Epochs**: 10 per rank
- **Optimizer / LR**: AdamW8bit, constant learning rate `2e-5`
- **Precision**: bf16 (required for Anima); LoRA save precision bf16
- **Seed**: 42
- **Network module**: `networks.lora_anima` (DiT/UNet LoRA only; no LLM adapter or text-encoder weights are included)

## Usage

Start the prompt with the trigger token, for example:

```text
tsukiyo_style, 1girl, solo, ...
```

Load the checkpoint in an Anima-compatible inference workflow (such as ComfyUI with the Anima workflow) alongside the Anima-Base v1.0 diffusion model, Qwen3-0.6B text encoder, and Qwen-Image VAE. Apply the LoRA with a multiplier in the tested range `0.8`–`1.2` (each epoch was sampled at `0.8`, `1.0` and `1.2` across 12 fixed prompts); choose the weight that best fits the desired prompt. Both `rank_32` and `rank_64` have per-epoch checkpoints, so you can compare earlier and later epochs.

## Limitations and notes

- Trained on a single artist-style collection of 435 images; outputs may reflect subject and composition patterns present in that set and can overfit at high multipliers or late epochs.
- The training images are not redistributed in this repository; only the LoRA weights are provided.
- The base model is released under the `circlestone-labs-non-commercial-license`. See the [Anima model card](https://huggingface.co/circlestone-labs/Anima) and [LICENSE.md](https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md) for the applicable terms.
- Users are responsible for using the adapters in compliance with the base model license and all applicable laws and platform policies.