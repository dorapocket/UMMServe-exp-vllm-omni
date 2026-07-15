# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JanusFlow-1.3B pipeline for vLLM-Omni.

JanusFlow (arXiv 2411.07975) is a unified model that couples a plain
Llama-1.3B LLM with a convolutional rectified-flow encoder/decoder for image
generation (ShallowUViT), a SigLIP tower for image understanding, and an
external SDXL VAE for latent decoding.

Key differences from SenseNova-U1 (the template this mirrors):
- The LLM is an unmodified HF ``LlamaForCausalLM`` with standard causal
  attention (no MoT branches, no 3D RoPE, no block-causal image attention).
- The flow enc/dec are separate conv modules (no patch-space FM head).
- Pixels come from a diffusers ``AutoencoderKL`` (``stabilityai/sdxl-vae``),
  lazily loaded on first text-to-image call.
- Output resolution is fixed at 384x384 (latent (B, 4, 48, 48)).

Supported modalities: text2img (rectified-flow ODE with prompt-masking CFG),
img2text and text2text (HF ``generate``). There is no img2img path.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoTokenizer, LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl import DistributedAutoencoderKL
from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

from .janus_flow_siglip import CLIPVisionTower
from .janus_flow_transformer import JanusFlowForCausalLM
from .janus_flow_uvit import ShallowUViTDecoder, ShallowUViTEncoder

logger = init_logger(__name__)


def _gpt2_byte_decoder() -> dict[str, int]:
    """unicode-char -> byte map used by GPT-2 byte-level BPE (reverse of
    ``bytes_to_unicode``). Cached on the function object."""
    cached = getattr(_gpt2_byte_decoder, "_cache", None)
    if cached is not None:
        return cached
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    decoder = {chr(c): b for b, c in zip(bs, cs)}
    _gpt2_byte_decoder._cache = decoder  # type: ignore[attr-defined]
    return decoder


# ---------------------------------------------------------------------------
# Constants (token strings; ids come from config.json)
# ---------------------------------------------------------------------------

IMAGE_GEN_TAG = "<｜begin▁of▁generation｜>"  # id 100007; BOS 100000 auto-prepended
IMAGE_PLACEHOLDER = "<image_placeholder>"  # id 100003

# Understanding system prompt (deepseek_old template WITH system message).
# Text-to-image uses an EMPTY system prompt (reference demo behaviour).
UND_SYSTEM_PROMPT = (
    "You are a helpful language and vision assistant. You are able to understand "
    "the visual content that the user provides, and assist the user with a variety "
    "of tasks using natural language."
)


# ---------------------------------------------------------------------------
# Config parsed from config.json
# ---------------------------------------------------------------------------


def _resolve_model_path(model_path: str) -> str:
    """Resolve a HuggingFace model ID or local path to a local directory."""
    if os.path.isdir(model_path):
        return model_path
    from huggingface_hub import snapshot_download

    return snapshot_download(model_path)


def _load_janus_flow_config(local_path: str):
    """Parse config.json into (top_cfg, llm_cfg, enc_params, dec_params, und_params)."""
    cfg_path = os.path.join(local_path, "config.json")
    with open(cfg_path, encoding="utf-8") as f:
        raw = json.load(f)

    lang_raw = dict(raw.get("language_config", {}))
    # Routing / serialization keys are not LlamaConfig hyper-parameters.
    for key in ("architectures", "model_type", "torch_dtype", "dtype"):
        lang_raw.pop(key, None)
    llm_cfg = LlamaConfig(**lang_raw)

    top_cfg = SimpleNamespace(
        num_image_tokens=int(raw.get("num_image_tokens", 576)),
        n_lat=int(raw.get("n_lat", 577)),
        latent_dim=int(raw.get("latent_dim", 4)),
        latent_hw=int(raw.get("latent_hw", 48)),
        img_size=int(raw.get("img_size", 384)),
        sdxl_vae_id=raw.get("sdxl_vae_id", "stabilityai/sdxl-vae"),
        sdxl_scaling_factor=float(raw.get("sdxl_scaling_factor", 0.13025)),
        bos_id=int(raw.get("bos_id", 100000)),
        eos_id=int(raw.get("eos_id", 100001)),
        pad_id=int(raw.get("pad_id", 100002)),
        image_id=int(raw.get("image_id", 100003)),
        image_beg_id=int(raw.get("image_beg_id", 100005)),
        image_end_id=int(raw.get("image_end_id", 100006)),
    )

    enc_params = dict(raw.get("vision_gen_enc_config", {}).get("params", {}))
    dec_params = dict(raw.get("vision_gen_dec_config", {}).get("params", {}))
    und_params = dict(raw.get("vision_und_enc_config", {}).get("params", {}))
    return top_cfg, llm_cfg, enc_params, dec_params, und_params


# ---------------------------------------------------------------------------
# Understanding image preprocessing (reference VLMImageProcessor)
# ---------------------------------------------------------------------------


def _expand2square(pil: Image.Image, bg=(127, 127, 127)) -> Image.Image:
    w, h = pil.size
    if w == h:
        return pil
    if w > h:
        out = Image.new(pil.mode, (w, w), bg)
        out.paste(pil, (0, (w - h) // 2))
    else:
        out = Image.new(pil.mode, (h, h), bg)
        out.paste(pil, ((h - w) // 2, 0))
    return out


def _preprocess_und_image(pil: Image.Image, size: int = 384) -> torch.Tensor:
    """Reference VLMImageProcessor: aspect-preserving BICUBIC resize (max side =
    ``size``, min side >= 14) -> expand2square(pad 127) -> rescale 1/255 ->
    normalize mean/std 0.5. Returns (1, 3, size, size) float32."""
    import torchvision.transforms.functional as TF

    pil = pil.convert("RGB")
    w, h = pil.size
    mx = max(w, h)
    new_h = max(int(h / mx * size), 14)
    new_w = max(int(w / mx * size), 14)
    pil = TF.resize(pil, [new_h, new_w], interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
    pil = _expand2square(pil, (127, 127, 127))
    arr = np.asarray(pil).astype(np.float32).transpose(2, 0, 1) / 255.0  # (3, S, S) in [0, 1]
    arr = (arr - 0.5) / 0.5  # -> [-1, 1]
    return torch.from_numpy(arr).unsqueeze(0)


def get_janus_flow_post_process_func(od_config: OmniDiffusionConfig):
    def post_process_func(x):
        return x

    return post_process_func


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class JanusFlowPipeline(nn.Module, SupportsComponentDiscovery, DiffusionPipelineProfilerMixin, CFGParallelMixin):
    """JanusFlow-1.3B text-to-image / understanding pipeline for vllm-omni.

    Builds the full model graph internally with module attribute names that
    match the checkpoint prefixes 1:1:
    - language_model: HF ``LlamaForCausalLM`` (AR decode + flow backbone)
    - vision_und_enc_model / vision_und_enc_aligner / beg_of_und_embed:
      SigLIP understanding branch
    - vision_gen_enc_model / vision_gen_enc_aligner: flow prologue
    - vision_gen_dec_aligner_norm / vision_gen_dec_aligner /
      vision_gen_dec_model: velocity head
    - sdxl_vae: external diffusers AutoencoderKL (lazy, NOT in the checkpoint)
    """

    support_image_input = True
    supports_request_batch = True

    # CPU-offload protocol: language_model carries the denoising backbone;
    # the conv/vit encoders are lightweight; the SDXL VAE only decodes.
    _dit_modules: ClassVar[list[str]] = ["language_model"]
    _encoder_modules: ClassVar[list[str]] = ["vision_und_enc_model", "vision_gen_enc_model"]
    _vae_modules: ClassVar[list[str]] = ["sdxl_vae"]
    _resident_modules: ClassVar[list[str]] = [
        "vision_gen_enc_aligner",
        "vision_gen_dec_aligner",
        "vision_gen_dec_aligner_norm",
        "vision_und_enc_aligner",
    ]

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        self.device = get_local_device()
        self.local_model_path = _resolve_model_path(od_config.model)

        (
            self.top_cfg,
            self.llm_cfg,
            enc_params,
            dec_params,
            und_params,
        ) = _load_janus_flow_config(self.local_model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(self.local_model_path)

        # Token-id shortcuts
        self.bos_id = self.top_cfg.bos_id
        self.eos_id = self.top_cfg.eos_id
        self.pad_id = self.top_cfg.pad_id
        self.image_id = self.top_cfg.image_id
        self.image_beg_id = self.top_cfg.image_beg_id
        self.image_end_id = self.top_cfg.image_end_id

        # Generation geometry: 48x48 latent -> 24x24 = 576 image tokens
        self.t_grid = self.top_cfg.latent_hw // 2

        # --- Modules (attribute names == checkpoint prefixes) ---
        # Native vLLM-Omni LLaMA backbone (TP-aware vLLM linears + vllm_omni
        # diffusion Attention), replacing HF LlamaForCausalLM.
        self.language_model = JanusFlowForCausalLM(self.llm_cfg, prefix="language_model")
        # Point `.transformer` at the real decoder module for any cache/offload
        # hooks that scan for it (mirrors SenseNova-U1).
        self.transformer = self.language_model.model

        self.vision_und_enc_model = CLIPVisionTower(**und_params)
        self.vision_und_enc_aligner = nn.Linear(1024, 2048, bias=True)
        self.beg_of_und_embed = nn.Parameter(torch.zeros(1, 2048))

        self.vision_gen_enc_model = ShallowUViTEncoder(**enc_params)
        self.vision_gen_enc_aligner = nn.Linear(768, 2048, bias=True)

        self.vision_gen_dec_aligner_norm = LlamaRMSNorm(2048, eps=self.llm_cfg.rms_norm_eps)
        self.vision_gen_dec_aligner = nn.Linear(2048, 768, bias=True)
        self.vision_gen_dec_model = ShallowUViTDecoder(**dec_params)

        # bfloat16 everywhere (the reference casts the whole model; the SDXL
        # VAE is bf16 too — fp16 is broken for it).
        self.to(dtype=torch.bfloat16)

        # SDXL VAE is NOT part of the checkpoint; lazily loaded on first t2i.
        self.sdxl_vae = None

        # Weight sources for diffusers_loader (single-file safetensors, no
        # index.json — fall_back_to_pt=False).
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=self.local_model_path,
                subfolder=None,
                revision=od_config.revision,
                prefix="",
                fall_back_to_pt=False,
            ),
        ]

        self.setup_diffusion_pipeline_profiler(
            enable_diffusion_pipeline_profiler=od_config.enable_diffusion_pipeline_profiler
        )

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _load_sdxl_vae(self):
        if self.sdxl_vae is None:
            logger.info("Loading SDXL VAE (DistributedAutoencoderKL) from %s", self.top_cfg.sdxl_vae_id)
            # stabilityai/sdxl-vae is a standalone VAE repo (config + weights at
            # root — no "vae" subfolder). bf16 is mandatory: this VAE is broken
            # in fp16.
            vae = DistributedAutoencoderKL.from_pretrained(
                self.top_cfg.sdxl_vae_id,
                torch_dtype=torch.bfloat16,
            )
            self.sdxl_vae = vae.to(self.device).eval()
        return self.sdxl_vae

    def _parse_request(self, req: DiffusionRequestBatch):
        """Extract common parameters from the request."""
        first_prompt = req.prompts[0]
        prompt = first_prompt if isinstance(first_prompt, str) else (first_prompt.get("prompt") or "")
        extra_args = getattr(req.sampling_params, "extra_args", {}) or {}

        img_size = self.top_cfg.img_size
        height = int(req.sampling_params.height) if req.sampling_params.height else img_size
        width = int(req.sampling_params.width) if req.sampling_params.width else img_size
        if (height, width) != (img_size, img_size):
            logger.warning(
                "JanusFlow only supports %dx%d output; requested %dx%d is ignored.",
                img_size,
                img_size,
                width,
                height,
            )

        cfg_weight = float(extra_args.get("cfg_weight", extra_args.get("guidance_scale", 2.0)))
        return SimpleNamespace(
            first_prompt=first_prompt,
            prompt=prompt,
            extra_args=extra_args,
            image_size=(img_size, img_size),
            num_steps=int(req.sampling_params.num_inference_steps or 30),
            cfg_weight=cfg_weight,
            batch_size=int(extra_args.get("batch_size", 1)),
            seed=int(req.sampling_params.seed) if req.sampling_params.seed is not None else 12345,
            max_tokens=int(extra_args.get("max_tokens", 512)),
            do_sample=bool(extra_args.get("do_sample", False)),
            temperature=float(extra_args.get("temperature", 1.0)),
            top_p=float(extra_args.get("top_p", 0.95)),
            ignore_eos=bool(extra_args.get("ignore_eos", False)),
        )

    def _extract_input_images(self, first_prompt):
        """Return a list of PIL images from ``multi_modal_data``, or *None*."""
        if isinstance(first_prompt, str):
            return None
        mm_data = first_prompt.get("multi_modal_data") or {}
        raw = mm_data.get("image") or mm_data.get("img2img")
        if raw is None:
            return None
        if not isinstance(raw, list):
            raw = [raw]
        images = []
        for item in raw:
            if isinstance(item, str):
                images.append(Image.open(item).convert("RGB"))
            elif isinstance(item, Image.Image):
                images.append(item.convert("RGB"))
            else:
                raise TypeError(f"Unsupported image type: {type(item)}")
        return images if images else None

    # -----------------------------------------------------------------------
    # Main forward
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        outputs: list[DiffusionOutput | None] = [None] * req.num_reqs
        text_groups: dict[tuple[bool, float, float, bool], list[tuple[int, Any]]] = {}

        for idx, request in enumerate(req.requests):
            single = DiffusionRequestBatch(requests=[request])
            p = self._parse_request(single)
            input_images = self._extract_input_images(p.first_prompt)
            modalities = p.first_prompt.get("modalities", []) if isinstance(p.first_prompt, dict) else []

            # The profiler warmup carries a dummy image but no modalities.
            if single.is_dummy_run():
                outputs[idx] = self._forward_t2i(p)
            elif "text" in modalities:
                if input_images is None:
                    key = (p.do_sample, p.temperature, p.top_p, p.ignore_eos)
                    text_groups.setdefault(key, []).append((idx, p))
                else:
                    outputs[idx] = self._forward_text(p, input_images)
            elif input_images is not None:
                raise ValueError("JanusFlow does not support img2img; use modalities=['text'] for understanding.")
            else:
                outputs[idx] = self._forward_t2i(p)

        for jobs in text_groups.values():
            group_outputs = self._forward_text_batch([p for _, p in jobs])
            for (idx, _), output in zip(jobs, group_outputs, strict=True):
                outputs[idx] = output

        assert all(output is not None for output in outputs)
        return [output for output in outputs if output is not None]

    # -----------------------------------------------------------------------
    # Text-to-image (rectified-flow ODE, faithful to reference demo)
    # -----------------------------------------------------------------------

    def _forward_t2i(self, p) -> DiffusionOutput:
        B = p.batch_size
        top = self.top_cfg

        # deepseek_old template with EMPTY system prompt for generation; the
        # tokenizer auto-prepends BOS; the trailing gen tag is embedded and
        # then dropped via [:, :-1] (its slot is taken by t_emb).
        prompt_str = f"User: {p.prompt}\n\nAssistant:" + IMAGE_GEN_TAG
        input_ids = torch.LongTensor(self.tokenizer.encode(prompt_str)).to(self.device)

        # Cond + uncond prefix embeddings (CFG via prompt masking)
        tokens = input_ids.unsqueeze(0).repeat(2 * B, 1)  # [2B, L+1]
        tokens[B:, 1:] = self.pad_id  # uncond: keep only BOS, pad the rest
        inputs_embeds = self.language_model.get_input_embeddings()(tokens)
        inputs_embeds = inputs_embeds[:, :-1, :]  # DROP last (<bog>); replaced by t_emb
        L = inputs_embeds.shape[1]  # text_len_eff (prompt_len - 1)

        # Additive 4-D causal masks (native backbone consumes an explicit mask,
        # not HF's 2-D-mask expansion). Full sequence = text_eff + t_emb + 576.
        seq_len = L + top.n_lat
        mask_cond = self._build_causal_mask(L, seq_len, B, uncond=False)
        mask_uncond = self._build_causal_mask(L, seq_len, B, uncond=True)

        # Init latent + schedule. Reference parity: torch.manual_seed + CPU
        # randn (generatorless), then move to device.
        torch.manual_seed(p.seed)
        z = torch.randn((B, top.latent_dim, top.latent_hw, top.latent_hw), dtype=torch.bfloat16).to(self.device)
        dt = 1.0 / p.num_steps
        do_true_cfg = p.cfg_weight > 0

        # Euler ODE (full re-forward each step; no cross-step KV caching)
        for step in range(p.num_steps):
            t_scalar = step / p.num_steps * 1000.0  # ASCENDING 0 -> <1000
            cond_kwargs = dict(
                inputs_embeds=inputs_embeds[:B],
                attention_mask=mask_cond,
                z=z,
                t=t_scalar,
            )
            uncond_kwargs = dict(
                inputs_embeds=inputs_embeds[B:],
                attention_mask=mask_uncond,
                z=z,
                t=t_scalar,
            )
            v = self.predict_noise_maybe_with_cfg(
                do_true_cfg=do_true_cfg,
                true_cfg_scale=p.cfg_weight,
                positive_kwargs=cond_kwargs,
                negative_kwargs=uncond_kwargs,
                cfg_normalize=False,
            )
            z = z + dt * v

        # Decode with the SDXL VAE: divide by scaling factor BEFORE decode.
        vae = self._load_sdxl_vae()
        img = vae.decode(z / top.sdxl_scaling_factor).sample
        img = img.float().clip_(-1.0, 1.0) * 0.5 + 0.5  # -> [0, 1]

        arr = (img.permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)
        images = [Image.fromarray(a) for a in arr]
        return DiffusionOutput(output=images[0] if images else None, custom_output={})

    def _build_causal_mask(self, text_len_eff: int, seq_len: int, batch: int, uncond: bool) -> torch.Tensor:
        """Additive (batch, 1, S, S) causal mask reproducing the reference 2-D
        mask fed to HF Llama (``attn[uncond, 1:text_len_eff] = 0``) combined with
        HF's internal causal expansion.

        Cond branch: plain causal. Uncond branch: causal AND text keys
        ``[1:text_len_eff]`` masked out — only BOS + t_emb + the 576 image keys
        are visible (classifier-free null branch)."""
        device = self.device
        dtype = torch.bfloat16
        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
        key_valid = torch.ones(seq_len, dtype=torch.bool, device=device)
        if uncond:
            key_valid[1:text_len_eff] = False
        allowed = causal & key_valid.unsqueeze(0)  # (S, S)
        mask = torch.zeros(1, 1, seq_len, seq_len, dtype=dtype, device=device)
        mask.masked_fill_(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
        return mask.expand(batch, 1, seq_len, seq_len)

    def predict_noise(self, inputs_embeds, attention_mask, z, t):
        """One CFG branch: gen-encode -> LLM -> velocity head. Returns v (b,4,48,48)."""
        b = z.shape[0]
        tt = torch.full((b,), t, dtype=z.dtype, device=z.device)
        x_emb, t_emb, hs = self.vision_gen_enc_model(z, tt)  # x_emb (b,768,24,24)
        z_emb = x_emb.view(b, x_emb.shape[1], -1).permute(0, 2, 1)  # (b,576,768)
        z_emb = self.vision_gen_enc_aligner(z_emb)  # (b,576,2048)
        llm_emb = torch.cat([inputs_embeds, t_emb.unsqueeze(1), z_emb], dim=1)  # (b, L+577, 2048)
        out = self.language_model(
            inputs_embeds=llm_emb,
            attention_mask=attention_mask,
            compute_logits=False,
        )
        h = out.hidden_states[:, -self.top_cfg.num_image_tokens :, :]
        h = self.vision_gen_dec_aligner(self.vision_gen_dec_aligner_norm(h))  # (b,576,768)
        h = h.reshape(b, self.t_grid, self.t_grid, 768).permute(0, 3, 1, 2)  # (b,768,24,24)
        v = self.vision_gen_dec_model(h, hs, t_emb)  # (b,4,48,48)
        return v

    def combine_cfg_noise(
        self,
        positive_noise_pred,
        negative_noise_pred,
        true_cfg_scale,
        cfg_normalize=False,
        kwargs: dict[str, Any] | None = None,
    ):
        """JanusFlow CFG operates on the velocity v (exact reference formula):
        ``v = cfg_weight * v_cond - (cfg_weight - 1) * v_uncond``. No cfg_norm."""
        v_cond = positive_noise_pred[0] if isinstance(positive_noise_pred, tuple) else positive_noise_pred
        v_uncond = negative_noise_pred[0] if isinstance(negative_noise_pred, tuple) else negative_noise_pred
        return true_cfg_scale * v_cond - (true_cfg_scale - 1.0) * v_uncond

    # -----------------------------------------------------------------------
    # Understanding (img2text) + text2text
    # -----------------------------------------------------------------------

    def _build_und_prompt(self, prompt: str, has_images: bool) -> str:
        content = prompt
        if has_images and IMAGE_PLACEHOLDER not in content:
            content = f"{IMAGE_PLACEHOLDER}\n{content}"
        return f"{UND_SYSTEM_PROMPT}\n\nUser: {content}\n\nAssistant:"

    def _expand_image_placeholders(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Replace each ``<image_placeholder>`` token with
        ``<image_beg>`` + 576 x ``<image_placeholder>`` + ``<image_end>``
        (reference ``add_image_token`` with add_special_token=False)."""
        positions = (input_ids == self.image_id).nonzero(as_tuple=True)[0].tolist()
        pieces = []
        start = 0
        for idx in positions:
            pieces.append(input_ids[start:idx])
            pieces.append(torch.tensor([self.image_beg_id], dtype=torch.long))
            pieces.append(torch.full((self.top_cfg.num_image_tokens,), self.image_id, dtype=torch.long))
            pieces.append(torch.tensor([self.image_end_id], dtype=torch.long))
            start = idx + 1
        pieces.append(input_ids[start:])
        return torch.cat(pieces)

    def _forward_text(self, p, input_images) -> DiffusionOutput:
        """Text output path for img2text (with images) and text2text."""
        has_images = input_images is not None
        sft_format = self._build_und_prompt(p.prompt, has_images)
        input_ids = torch.LongTensor(self.tokenizer.encode(sft_format))  # BOS auto-prepended
        if has_images:
            input_ids = self._expand_image_placeholders(input_ids)
        input_ids = input_ids.unsqueeze(0).to(self.device)  # [1, T]

        inputs_embeds = self.language_model.get_input_embeddings()(input_ids)

        if has_images:
            pixel_values = torch.cat(
                [_preprocess_und_image(im, size=self.top_cfg.img_size) for im in input_images],
                dim=0,
            ).to(self.device, dtype=torch.bfloat16)  # (n, 3, 384, 384)

            feats = self.vision_und_enc_model(pixel_values)  # (n, 576, 1024)
            feats = self.vision_und_enc_aligner(feats)  # (n, 576, 2048)
            n = feats.shape[0]
            beg = self.beg_of_und_embed[0].detach().clone().view(1, 1, -1).repeat(n, 1, 1)
            img_embeds = torch.cat([beg.to(feats.dtype), feats], dim=1)  # (n, 577, 2048)

            # images_seq_mask covers <image_beg> + the 576 image tokens
            seq_mask = (input_ids == self.image_id) | (input_ids == self.image_beg_id)  # (1, T)
            hidden = inputs_embeds.shape[-1]
            flat = inputs_embeds.view(-1, hidden)
            flat[seq_mask.view(-1)] = img_embeds.reshape(-1, hidden).to(flat.dtype)
            inputs_embeds = flat.view(1, -1, hidden)

        answer = self._greedy_decode(inputs_embeds, p)
        logger.info("Text generation: %d chars", len(answer))
        return DiffusionOutput(output=answer, custom_output={"text_output": answer})

    @staticmethod
    def _causal_padding_mask(valid_tokens: torch.Tensor, query_len: int, dtype: torch.dtype) -> torch.Tensor:
        batch, key_len = valid_tokens.shape
        if query_len == key_len:
            causal = torch.ones((query_len, key_len), device=valid_tokens.device, dtype=torch.bool).tril()
            allowed = valid_tokens[:, None, None, :] & causal[None, None, :, :]
        else:
            allowed = valid_tokens[:, None, None, :].expand(batch, 1, query_len, key_len)
        mask = torch.zeros(allowed.shape, device=valid_tokens.device, dtype=dtype)
        return mask.masked_fill(~allowed, torch.finfo(dtype).min)

    def _clean_generated_text(self, ids: list[int]) -> str:
        text = self._decode_tokens([token for token in ids if token != self.eos_id])
        for stop in ("\n\nUser:", "\nUser:", "User:"):
            idx = text.find(stop)
            if idx != -1:
                text = text[:idx]
        return text.strip()

    @torch.inference_mode()
    def _forward_text_batch(self, params: list[Any]) -> list[DiffusionOutput]:
        """Right-padded prefill plus per-layer cached decode for pure text."""
        if not params:
            return []
        device = self.device
        dtype = torch.bfloat16
        token_lists = [
            self.tokenizer.encode(self._build_und_prompt(p.prompt, False))
            for p in params
        ]
        lengths = torch.tensor([len(ids) for ids in token_lists], device=device, dtype=torch.long)
        max_prompt = int(lengths.max().item())
        batch = len(params)
        input_ids = torch.full((batch, max_prompt), self.pad_id, device=device, dtype=torch.long)
        valid = torch.zeros((batch, max_prompt), device=device, dtype=torch.bool)
        for row, ids in enumerate(token_lists):
            n = len(ids)
            input_ids[row, :n] = torch.tensor(ids, device=device, dtype=torch.long)
            valid[row, :n] = True

        embed = self.language_model.get_input_embeddings()
        inputs_embeds = embed(input_ids)
        position_ids = torch.arange(max_prompt, device=device).unsqueeze(0).expand(batch, -1)
        out = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=self._causal_padding_mask(valid, max_prompt, dtype),
            position_ids=position_ids,
            compute_logits=False,
            use_cache=True,
        )
        rows = torch.arange(batch, device=device)
        logits = self.language_model.compute_logits(out.hidden_states[rows, lengths - 1])
        past_key_values = out.past_key_values

        generated: list[list[int]] = [[] for _ in params]
        active_indices = list(range(batch))

        def sample(logit_rows: torch.Tensor, active_params: list[Any]) -> torch.Tensor:
            tokens = torch.empty(len(active_params), device=device, dtype=torch.long)
            for row, p in enumerate(active_params):
                if p.do_sample and p.temperature > 0:
                    probs = torch.softmax(logit_rows[row].float() / p.temperature, dim=-1)
                    tokens[row] = torch.multinomial(probs, num_samples=1).squeeze(0)
                else:
                    tokens[row] = torch.argmax(logit_rows[row], dim=-1)
            return tokens

        next_ids = sample(logits, params)
        max_tokens = max(p.max_tokens for p in params)
        for step in range(max_tokens):
            keep_rows: list[int] = []
            for active_row, original_row in enumerate(active_indices):
                p = params[original_row]
                token = int(next_ids[active_row].item())
                generated[original_row].append(token)
                if token == self.eos_id and not p.ignore_eos:
                    continue
                if step + 1 < p.max_tokens:
                    keep_rows.append(active_row)
            if not keep_rows:
                break

            keep = torch.tensor(keep_rows, device=device, dtype=torch.long)
            active_indices = [active_indices[row] for row in keep_rows]
            valid = valid.index_select(0, keep)
            lengths = lengths.index_select(0, keep)
            next_ids = next_ids.index_select(0, keep)
            past_key_values = tuple(
                (key.index_select(0, keep), value.index_select(0, keep))
                for key, value in past_key_values
            )

            valid = torch.cat(
                (valid, torch.ones((len(active_indices), 1), device=device, dtype=torch.bool)),
                dim=1,
            )
            decode_ids = next_ids.view(len(active_indices), 1)
            out = self.language_model(
                inputs_embeds=embed(decode_ids),
                attention_mask=self._causal_padding_mask(valid, 1, dtype),
                position_ids=(lengths + step).view(len(active_indices), 1),
                compute_logits=False,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            logits = self.language_model.compute_logits(out.hidden_states[:, -1])
            next_ids = sample(logits, [params[row] for row in active_indices])

        answers = [self._clean_generated_text(ids) for ids in generated]
        logger.info("Batched cached text generation: batch=%d, tokens=%d", batch, sum(map(len, generated)))
        return [DiffusionOutput(output=answer, custom_output={"text_output": answer}) for answer in answers]

    @torch.inference_mode()
    def _greedy_decode(self, inputs_embeds: torch.Tensor, p) -> str:
        """Autoregressive decode with the native backbone.

        Faithful to the reference ``language_model.generate(..., do_sample=False,
        use_cache=True)`` greedy path, but driven by a dense full-sequence
        re-forward each token (no KV cache) against the native LLaMA backbone.
        """
        embed = self.language_model.get_input_embeddings()
        cur = inputs_embeds  # (1, T, H)
        generated: list[int] = []
        for _ in range(p.max_tokens):
            out = self.language_model(inputs_embeds=cur, attention_mask=None, compute_logits=True)
            logits = out.logits[:, -1, :]  # (1, vocab)
            if p.do_sample and p.temperature > 0:
                probs = torch.softmax(logits.float() / p.temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                next_id = torch.argmax(logits, dim=-1)
            token_id = int(next_id.item())
            if token_id == self.eos_id and not p.ignore_eos:
                break
            generated.append(token_id)
            next_embed = embed(next_id.view(1, 1))  # (1, 1, H)
            cur = torch.cat([cur, next_embed.to(cur.dtype)], dim=1)
        return self._clean_generated_text(generated)

    def _decode_tokens(self, ids: list[int]) -> str:
        """Decode ids with a GPT-2 byte-level decoder.

        This checkpoint's tokenizer loads as a slow ``LlamaTokenizer`` that does
        NOT apply the byte-level (``Ġ``/``Ċ``) unicode->byte remapping, so its
        ``decode`` leaks ``Ġ``/``Ċ`` markers. Reconstruct the bytes ourselves,
        matching how a GPT-2 byte-BPE tokenizer is meant to decode.
        """
        toks = self.tokenizer.convert_ids_to_tokens(ids, skip_special_tokens=True)
        joined = "".join(toks)
        byte_decoder = _gpt2_byte_decoder()
        try:
            return bytearray(byte_decoder[c] for c in joined).decode("utf-8", errors="replace")
        except KeyError:
            # Any char outside the byte map (shouldn't happen for this tokenizer)
            # falls back to the tokenizer's own decode.
            return self.tokenizer.decode(ids, skip_special_tokens=True)

    # -----------------------------------------------------------------------
    # Weight loading
    # -----------------------------------------------------------------------

    # Unused SigLIP attention-pooling head (understanding uses ignore_head=True)
    _SKIP_PREFIXES = ("vision_und_enc_model.vision_tower.attn_pool",)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Loader for the native backbone.

        The LLaMA backbone fuses q/k/v -> ``qkv_proj`` (QKVParallelLinear) and
        gate/up -> ``gate_up_proj`` (MergedColumnParallelLinear), so the
        checkpoint's separate ``q_proj/k_proj/v_proj`` and ``gate_proj/up_proj``
        tensors are routed through ``stacked_params_mapping``. Everything else
        (UViT enc/dec, SigLIP tower, aligners, ``beg_of_und_embed``, embeddings,
        lm_head, norms) copies 1:1. The SigLIP ``attn_pool`` head is skipped.
        """
        stacked_params_mapping = [
            # (fused_param_suffix, checkpoint_suffix, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        self.stacked_params_mapping = stacked_params_mapping

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            if name.startswith(self._SKIP_PREFIXES):
                continue

            loaded = False
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                stacked_name = name.replace(weight_name, param_name)
                if stacked_name not in params_dict:
                    break
                param = params_dict[stacked_name]
                weight_loader = getattr(param, "weight_loader", None)
                if weight_loader is not None:
                    weight_loader(param, loaded_weight, shard_id)
                else:
                    raise RuntimeError(f"Fused param {stacked_name} lacks a weight_loader")
                loaded_params.add(stacked_name)
                loaded = True
                break
            if loaded:
                continue

            if name not in params_dict:
                # e.g. non-parameter buffers or unexpected keys; skip silently
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", None)
            if weight_loader is not None:
                weight_loader(param, loaded_weight)
            else:
                assert param.shape == loaded_weight.shape, (
                    f"Shape mismatch for {name}: param={param.shape} vs loaded={loaded_weight.shape}"
                )
                param.data.copy_(loaded_weight)
            loaded_params.add(name)

        return loaded_params
