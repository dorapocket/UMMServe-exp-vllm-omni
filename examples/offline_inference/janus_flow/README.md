# JanusFlow-1.3B (vLLM-Omni offline inference)

JanusFlow-1.3B is a unified model: a Llama-1.3B LLM + a convolutional
rectified-flow encoder/decoder (ShallowUViT) for image generation, a SigLIP
tower for image understanding, and an external SDXL VAE
(`stabilityai/sdxl-vae`, pulled from the HF cache on first t2i call).

Supported modalities: `text2img`, `img2text`, `text2text` (no img2img).
Output resolution is fixed at **384x384**.

## Usage

Text-to-image (defaults: 30 steps, cfg_weight 2.0, seed 12345):

```bash
python end2end.py --prompt "A cute and adorable baby fox with big brown eyes"
```

Image understanding:

```bash
python end2end.py --modality img2text --prompt "Describe this image" --image photo.jpg
```

Text chat:

```bash
python end2end.py --modality text2text --prompt "What is the capital of France?" \
    --max-tokens 512
```

CFG parallel (cond/uncond branches on 2 GPUs):

```bash
python end2end.py --prompt "A red panda" --cfg-parallel-size 2
```

## Notable arguments

| Flag | Default | Notes |
|---|---|---|
| `--model` | local JanusFlow-1.3B checkpoint | path or HF ID |
| `--modality` | `auto` | `img2text` if `--image` given, else `text2img` |
| `--num-steps` | 30 | rectified-flow Euler steps |
| `--cfg-weight` | 2.0 | `v = w*v_cond - (w-1)*v_uncond` |
| `--seed` | 12345 | `torch.manual_seed` parity with the reference demo |
| `--max-tokens` | 512 | text generation length |
| `--do-sample` | off | greedy decoding by default (`--temperature`, `--top-p` apply when set) |
| `--cfg-parallel-size` | 1 | 2 = one CFG branch per GPU |
| `--enforce-eager` | off | disable torch.compile |
