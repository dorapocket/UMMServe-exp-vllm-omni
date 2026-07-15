# Show-o2-1.5B

## Architecture

Show-o2 is a unified AR + rectified-flow model built on a stock **Qwen2.5-1.5B** backbone. A single packed `[text tokens, time-embed slot, image tokens]` sequence flows through the LLM; understanding uses the language head, while image generation uses a separate 10-layer flow/diffusion head on top of the LLM hidden states. Latents come from a **Wan2.1 3D-causal VAE** (external `Wan2.1_VAE.pth`).

| Feature | Description |
| :------ | :---------- |
| **Model type** | Unified LLM (single-stage diffusion pipeline) |
| **Base LLM** | Qwen2.5-1.5B (28 layers, hidden 1536, vocab 151669) |
| **Image encoder** | Dual-path: SigLIP `und` branch (26 layers) + `gen` patch embed, fused |
| **Image generation** | Rectified-flow (velocity), Euler sampler, N-1 steps over N shifted time points |
| **Diffusion head** | 10 ModulatedAttentionBlocks (adaLN over image spans) + FinalLayer |
| **VAE** | Wan2.1 3D-causal VAE (8x spatial, z_dim 16), weights from a separate `.pth` |
| **Attention** | Causal for text, fully bidirectional within each image span (omni mask) |
| **Parallelism** | CFG parallelism (cond/uncond branch split across GPUs) |
| **Modalities** | text2img, img2text (understanding), text2text |

The trained default resolution is **432x432** (54x54x16 latent, 27x27 = 729 image tokens + 1 time slot).

## Setup

The checkpoint directory must contain `config.json` (`model_type: custom_show_o2`), the single-file `pytorch_model.bin`, tokenizer files, and `Wan2.1_VAE.pth` (path taken from `vae_pretrained_model_path` in `config.json`, resolved relative to the model directory).

## Quick Start

```bash
cd examples/offline_inference/show_o2

# Text-to-image (defaults: 432x432, 50 steps, guidance 5.0, time shift 3.0, seed 42)
python end2end.py --prompt "A cute cat sitting on a windowsill, soft natural light"

# Image understanding (img2text)
python end2end.py --modality img2text \
                  --prompt "Please describe this image in detail." \
                  --image photo.jpg

# Text-to-text (pure chat)
python end2end.py --modality text2text \
                  --prompt "What is the capital of France?"

# CFG parallel across 2 GPUs (cond / uncond branches)
python end2end.py --prompt "A red apple on a wooden table" --cfg-parallel-size 2

# Disable CFG (single-branch)
python end2end.py --prompt "A red apple on a wooden table" --guidance-scale 0
```

## Key arguments

| Argument | Default | Meaning |
| :------- | :------ | :------ |
| `--modality` | `auto` | `text2img` / `img2text` / `text2text` (`auto`: images present -> img2text) |
| `--height` / `--width` | 432 | Output resolution (square; rounded to a multiple of 16) |
| `--num-steps` | 50 | Flow-matching time points (N-1 Euler steps) |
| `--guidance-scale` | 5.0 | CFG scale (`v = v_u + s * (v_c - v_u)`); 0 disables CFG |
| `--time-shifting-factor` | 3.0 | Schedule shift `t <- t / (t + s - s*t)` |
| `--seed` | 42 | Noise seed |
| `--max-tokens` | 300 | Max new tokens (text outputs) |
| `--temperature` / `--top-k` | 1.0 / 1 | Text sampling (top-k 1 = greedy, reference default) |
| `--cfg-parallel-size` | 1 | GPUs for CFG branch parallelism |

## Notes

- Image editing (img2img) is not supported by this port.
- Understanding runs the model in its serving dtype (bf16); the reference runs
  MMU in fp32, so occasional greedy-token drift vs. the reference is expected
  and acceptable.
- Supported `extra_args`: `guidance_scale`, `time_shifting_factor`,
  `max_new_tokens` (alias `max_tokens`), `temperature`, `top_k`.
