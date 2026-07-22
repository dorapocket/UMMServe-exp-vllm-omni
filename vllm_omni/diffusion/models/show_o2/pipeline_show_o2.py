# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Show-o2 Pipeline for vLLM-Omni.

Show-o2 is a unified AR + rectified-flow model. A single stock Qwen2.5-1.5B
backbone processes a packed ``[text tokens, time-embed slot, image tokens]``
sequence; understanding uses the language head (``lm_head``), generation uses a
separate 10-layer flow/diffusion head. There is no MoT and no dual experts
(unlike SenseNova-U1); positions are plain 1-D sequential (no mRoPE).

Text-to-image is a faithful port of the reference ``inference_t2i.py`` +
``transport`` Euler sampler:

    dual_path_encode(x_t) -> inject(time, image) -> Qwen2.5 (eager, omni mask)
      -> diff_proj -> 10x diffusion head -> FinalLayer -> take image rows
      -> drop time slot -> unpatchify -> CFG combine (via CFGParallelMixin)

State ``x_t`` is kept fp32 across Euler steps (matching torchdiffeq's
``odeint``, which floats the state); the network runs in bf16. The update sign
is ``x += v*dt`` (t ascends 0 -> 1).

Understanding (img2text) and text chat (text2text) follow the reference
``inference_mmu.py``: VAE-encode the input image, run the dual-path encoder,
pack ``[sys, boi, time(t=1), image, eoi, question, assistant]`` and greedily
decode with a causal + bidirectional-image-span mask.

The Wan2.1 VAE weights live in a SEPARATE ``.pth`` next to the checkpoint and
are loaded lazily (never part of ``weights_sources``).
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
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

from .diffusion_head import (
    DiffusionHeadConfig,
    FinalLayer,
    ModulatedAttentionBlock,
    RMSNorm,
    TimestepEmbedder,
    apply_rotary_pos_emb,
)
from .show_o2_transformer import Qwen2ForCausalLM, ShowO2Qwen2Config
from .schedule import build_omni_attn_mask, build_timesteps

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Defaults (configs/showo2_1.5b_demo_432x432.yaml)
# ---------------------------------------------------------------------------

DEFAULT_RESOLUTION = 432
DEFAULT_NUM_INFERENCE_STEPS = 50  # Euler does N-1 steps over the N points
DEFAULT_GUIDANCE_SCALE = 5.0
DEFAULT_TIME_SHIFTING_FACTOR = 3.0
DEFAULT_MMU_MAX_NEW_TOKENS = 300
DEFAULT_TEXT_BUDGET = 290  # max_text_len at 432: 1024 - 730 - 4

# reference max_seq_length per resolution (configs/*.yaml)
_MAX_SEQ_LEN = {432: 1024, 512: 1280, 1024: 4352}


def _resolve_model_path(model_path: str) -> str:
    """Resolve a HuggingFace model ID or local path to a local directory."""
    if os.path.isdir(model_path):
        return model_path
    from huggingface_hub import snapshot_download

    return snapshot_download(model_path)


def _load_show_o2_config(local_path: str) -> SimpleNamespace:
    cfg_path = os.path.join(local_path, "config.json")
    with open(cfg_path, encoding="utf-8") as f:
        raw = json.load(f)
    llm_raw = raw.get("llm_config", {})
    rope_params = llm_raw.get("rope_parameters") or {}
    llm_cfg = ShowO2Qwen2Config(
        vocab_size=llm_raw.get("vocab_size", 151669),
        hidden_size=llm_raw.get("hidden_size", 1536),
        intermediate_size=llm_raw.get("intermediate_size", 8960),
        num_hidden_layers=llm_raw.get("num_hidden_layers", 28),
        num_attention_heads=llm_raw.get("num_attention_heads", 12),
        num_key_value_heads=llm_raw.get("num_key_value_heads", 2),
        rms_norm_eps=llm_raw.get("rms_norm_eps", 1e-6),
        rope_theta=llm_raw.get("rope_theta", rope_params.get("rope_theta", 1000000.0)),
        max_position_embeddings=llm_raw.get("max_position_embeddings", 32768),
        tie_word_embeddings=llm_raw.get("tie_word_embeddings", False),
    )
    return SimpleNamespace(
        llm_config=llm_cfg,
        image_latent_dim=raw.get("image_latent_dim", 16),
        patch_size=raw.get("patch_size", 2),
        clip_latent_dim=raw.get("clip_latent_dim", 1152),
        hidden_size=raw.get("hidden_size", 1536),
        num_diffusion_layers=raw.get("num_diffusion_layers", 10),
        add_time_embeds=raw.get("add_time_embeds", True),
        add_qk_norm=raw.get("add_qk_norm", True),
        siglip_num_hidden_layers=raw.get("siglip_num_hidden_layers", 26),
        siglip_num_attention_heads=raw.get("siglip_num_attention_heads", 16),
        siglip_intermediate_size=raw.get("siglip_intermediate_size", 4304),
        siglip_num_positions=raw.get("siglip_num_positions", 729),
        vae_type=raw.get("vae_type", "wan21"),
        vae_pretrained_model_path=raw.get("vae_pretrained_model_path", "Wan2.1_VAE.pth"),
        boi_id=raw.get("boi_id", 151652),
        eoi_id=raw.get("eoi_id", 151653),
        img_pad_id=raw.get("img_pad_id", 151655),
        bos_id=raw.get("bos_id", 151644),
        eos_id=raw.get("eos_id", 151645),
    )


class PatchEmbed(nn.Module):
    """2D latent -> patch tokens (Conv2d stride=patch). Port of the reference
    ``modules.py`` PatchEmbed (flatten=True, bias=True)."""

    def __init__(self, patch_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)  # BCHW -> B,N,C


def _interpolate_pos_encoding(dim, position_embedding, height, width, patch_size):
    """Port of models/misc.py:interpolate_pos_encoding (dynamic-res und pos emb).
    Used when the target latent grid != the trained 27x27 (i.e. HQ 512/1024)."""
    num_positions = position_embedding.weight.shape[0]
    patch_pos_embed = position_embedding.weight.unsqueeze(0)
    new_h = height // patch_size
    new_w = width // patch_size
    sqrtn = int(round(num_positions**0.5))
    patch_pos_embed = patch_pos_embed.reshape(1, sqrtn, sqrtn, dim).permute(0, 3, 1, 2)
    patch_pos_embed = F.interpolate(patch_pos_embed, size=(new_h, new_w), mode="bicubic", align_corners=False)
    return patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)


def _prepare_gen_input(prompts, tokenizer, num_image_tokens, *, bos_id, eos_id, boi_id, eoi_id, pad_id, img_pad_id, max_text_len, device):
    """Byte-parity port of the reference ``models/misc.py:prepare_gen_input``.

    Layout per prompt: ``[bos] text [boi] [img_pad]*N [eoi] [eos] [pad]*``.
    The null (CFG uncond) branch drops the text but keeps the same padded
    length, so cond/uncond masks are equal-sized.
    ``modality_positions = [len(text)+2, N]`` (offset = bos + text + boi).
    """
    batch_text_tokens = []
    batch_modality_positions = []
    batch_text_tokens_null = []
    batch_modality_positions_null = []
    for prompt in prompts:
        text_tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"][:max_text_len]

        modality_positions = torch.tensor([len(text_tokens) + 1 + 1, num_image_tokens]).unsqueeze(0)
        text_tokens = (
            [bos_id]
            + text_tokens
            + [boi_id]
            + [img_pad_id] * num_image_tokens
            + [eoi_id, eos_id]
            + [pad_id] * (max_text_len - len(text_tokens))
        )
        batch_text_tokens.append(torch.tensor(text_tokens))
        batch_modality_positions.append(modality_positions)

        modality_positions_null = torch.tensor([0 + 1 + 1, num_image_tokens]).unsqueeze(0)
        text_tokens_null = (
            [bos_id] + [boi_id] + [img_pad_id] * num_image_tokens + [eoi_id, eos_id] + [pad_id] * max_text_len
        )
        batch_text_tokens_null.append(torch.tensor(text_tokens_null))
        batch_modality_positions_null.append(modality_positions_null)

    return (
        torch.stack(batch_text_tokens, 0).to(device),
        torch.stack(batch_text_tokens_null, 0).to(device),
        torch.stack(batch_modality_positions, 0).to(device),
        torch.stack(batch_modality_positions_null, 0).to(device),
    )


def get_show_o2_post_process_func(od_config: OmniDiffusionConfig):
    def post_process_func(x):
        return x

    return post_process_func


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class ShowO2Pipeline(nn.Module, SupportsComponentDiscovery, DiffusionPipelineProfilerMixin, CFGParallelMixin):
    """Show-o2 text-to-image / understanding / chat pipeline for vllm-omni.

    Submodule names are 1:1 with the checkpoint's top-level prefixes:
    ``showo`` (Qwen2.5 backbone), ``image_embedder_und`` / ``image_embedder_gen``
    (latent patch embeds), ``und_trans`` (26-layer SigLIP encoder),
    ``position_embedding``, ``fusion_proj``, ``time_embed`` / ``time_embed_proj``
    / ``diff_proj``, ``diffusion_head_a`` (10 blocks) and ``diffusion_head_b``.
    ``wan_vae`` is external (separate ``.pth``, lazily constructed).
    """

    support_image_input = True
    # vLLM-Omni's request scheduler may coalesce independent requests.  Text
    # requests use one cached AR batch; image-generation/MMU requests retain
    # their reference single-request implementation and are executed in
    # scheduler order inside the same call.
    supports_request_batch = True

    # CPU-offload protocol: the Qwen2.5 backbone carries the denoising
    # compute; every other encoder/head module runs *inside* the per-step
    # velocity evaluation too, so they stay resident. The Wan VAE is a plain
    # (non-nn.Module) lazy attribute and is not listed.
    _dit_modules: ClassVar[list[str]] = ["showo"]
    _encoder_modules: ClassVar[list[str]] = []
    _vae_modules: ClassVar[list[str]] = []
    _resident_modules: ClassVar[list[str]] = [
        "image_embedder_und",
        "image_embedder_gen",
        "und_trans",
        "position_embedding",
        "fusion_proj",
        "time_embed",
        "time_embed_proj",
        "diff_proj",
        "diffusion_head_a",
        "diffusion_head_b",
    ]

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        self.device = get_local_device()
        model_path = od_config.model
        self.local_model_path = _resolve_model_path(model_path)

        self.config = _load_show_o2_config(self.local_model_path)
        cfg = self.config
        llm_cfg = cfg.llm_config
        hidden = llm_cfg.hidden_size  # 1536
        clip_dim = cfg.clip_latent_dim  # 1152
        z_dim = cfg.image_latent_dim  # 16
        patch = cfg.patch_size  # 2

        self.tokenizer = AutoTokenizer.from_pretrained(self.local_model_path)
        self.bos_id = cfg.bos_id
        self.eos_id = cfg.eos_id
        self.boi_id = cfg.boi_id
        self.eoi_id = cfg.eoi_id
        self.img_pad_id = cfg.img_pad_id
        self.pad_id = self.tokenizer.pad_token_id

        # --- backbone: eager Qwen2.5 (vocab already resized to 151669) ---
        self.showo = Qwen2ForCausalLM(llm_cfg)
        # Cache backends hook pipeline.transformer; point at the real decoder.
        self.transformer = self.showo.model

        # --- dual-path image encoder ---
        self.image_embedder_und = PatchEmbed(patch, z_dim, clip_dim)  # -> 1152
        self.image_embedder_gen = PatchEmbed(patch, z_dim, hidden)  # -> 1536
        self.und_trans = self._build_siglip_encoder(cfg)  # 26 layers
        self.position_embedding = nn.Embedding(cfg.siglip_num_positions, clip_dim)
        self.fusion_proj = nn.Sequential(
            RMSNorm(clip_dim + hidden),
            nn.Linear(clip_dim + hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

        # --- rectified-flow velocity head (geometry FIXED, only depth from cfg) ---
        dh = DiffusionHeadConfig()  # hidden=2048
        self.time_embed = TimestepEmbedder(dh.hidden_size)
        self.diff_proj = nn.Sequential(
            nn.Linear(hidden, dh.hidden_size),
            nn.GELU(),
            nn.Linear(dh.hidden_size, dh.hidden_size),
        )
        self.time_embed_proj = nn.Linear(dh.hidden_size, hidden)
        self.diffusion_head_a = nn.ModuleList(
            [ModulatedAttentionBlock(dh, i) for i in range(cfg.num_diffusion_layers)]
        )
        self.diffusion_head_b = FinalLayer(dh.hidden_size, patch, z_dim)
        self._dh_config = dh

        # --- Wan2.1 VAE: loaded lazily from a separate .pth (NOT in ckpt) ---
        self.wan_vae = None

        # Weight source for diffusers_loader. The checkpoint was converted once
        # from pytorch_model.bin -> model.safetensors (see scripts/convert), so
        # the loader picks up the safetensors file and standard load_weights runs.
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

    @staticmethod
    def _build_siglip_encoder(cfg) -> nn.Module:
        from transformers import SiglipVisionConfig
        from transformers.models.siglip.modeling_siglip import SiglipEncoder

        siglip_cfg = SiglipVisionConfig(
            hidden_size=cfg.clip_latent_dim,
            num_hidden_layers=cfg.siglip_num_hidden_layers,
            num_attention_heads=cfg.siglip_num_attention_heads,
            intermediate_size=cfg.siglip_intermediate_size,
            patch_size=14,
            image_size=384,
        )
        siglip_cfg._attn_implementation = "sdpa"
        return SiglipEncoder(siglip_cfg)

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    @property
    def dtype(self) -> torch.dtype:
        return next(self.image_embedder_gen.parameters()).dtype

    def _resolve_vae_path(self) -> str:
        raw = self.config.vae_pretrained_model_path
        local = os.path.join(self.local_model_path, raw)
        if os.path.exists(local):
            return local
        if os.path.exists(raw):
            return raw
        raise FileNotFoundError(
            f"Wan2.1 VAE weights not found: neither {local!r} nor {raw!r} exists. "
            "Place Wan2.1_VAE.pth next to the checkpoint or set an absolute "
            "vae_pretrained_model_path in config.json."
        )

    def _ensure_vae(self):
        """Lazily construct + load the Wan2.1 VAE (weights from a separate .pth)."""
        if self.wan_vae is not None:
            return
        from .vae import WanVAE

        vae_pth = self._resolve_vae_path()
        logger.info("Loading Wan2.1 VAE from %s", vae_pth)
        self.wan_vae = WanVAE(
            z_dim=self.config.image_latent_dim,
            vae_pth=vae_pth,
            dtype=self.dtype,
            device=self.device,
        )

    def _dual_path_encode(self, image_latents: torch.Tensor):
        """Reference forward L288-326: und (SigLIP) + gen patch embeds -> fusion.
        image_latents: (B, C, h, w). Returns (image_embeds (B, N, hidden), h_, w_)."""
        dtype = self.dtype
        x = image_latents.to(dtype)
        b, c, h, w = x.shape
        p = self.config.patch_size
        h_, w_ = h // p, w // p

        emb_und = self.image_embedder_und(x)  # (B, N, clip_dim)
        emb_gen = self.image_embedder_gen(x)  # (B, N, hidden)

        n = emb_und.shape[1]
        if self.position_embedding.weight.shape[0] == n:
            ids = torch.arange(n, device=x.device)
            emb_und = emb_und + self.position_embedding(ids)
        else:
            emb_und = emb_und + _interpolate_pos_encoding(
                self.config.clip_latent_dim, self.position_embedding, h, w, p
            ).to(emb_und.dtype)
        emb_und = self.und_trans(inputs_embeds=emb_und).last_hidden_state
        image_embeds = self.fusion_proj(torch.cat([emb_und, emb_gen], dim=-1))
        return image_embeds, h_, w_

    def _build_input_embeds(self, text_tokens, image_embeds, time_embeds_proj, modality_positions):
        """Reference forward L345-371 (add_time_embeds branch): text token embeds
        with the time slot + image embeds scattered into each image span."""
        input_embeds = self.showo.model.embed_tokens(text_tokens)  # (B, S, hidden)
        input_embeds = input_embeds.clone()
        num_mod = modality_positions.size(1)
        for i, modality_batch in enumerate(modality_positions):
            for j, (offset, length) in enumerate(modality_batch):
                off, ln = int(offset), int(length)
                if ln == 0:
                    continue
                idx = i * num_mod + j
                input_embeds[i, off] = time_embeds_proj[idx].to(input_embeds.dtype)
                input_embeds[i, off + 1 : off + ln] = image_embeds[idx, : ln - 1].to(input_embeds.dtype)
        return input_embeds

    def _unpatchify(self, x, h_, w_):
        """Reference model.unpatchify (T=0) + the (i j k -> i k j) reshape at
        forward L426-430. x: (num, N, p*p*c). Returns (num, c, h, w)."""
        c = self.config.image_latent_dim
        p = self.config.patch_size
        num = x.shape[0]
        x = x.reshape(num, h_, w_, p, p, c)
        imgs = x.reshape(num, h_ * p * w_ * p, c)  # (num, h_*p*w_*p, c)
        imgs = imgs.transpose(1, 2)  # i j k -> i k j
        return imgs.reshape(num, c, h_ * p, w_ * p)

    # -----------------------------------------------------------------------
    # Velocity prediction — single CFG branch (mixin drives cond/uncond)
    # -----------------------------------------------------------------------

    def predict_noise(self, *, x_t, t, text_tokens, modality_positions, omni_mask):
        """One rectified-flow drift eval for ONE CFG branch.

        x_t: (B, C, h, w) latent; t: python float in [0, 1);
        text_tokens: (B, S) packed token ids; omni_mask: (B, 1, S, S) additive.
        Returns velocity (B, C, h, w). Kept single-branch so CFGParallelMixin
        can split cond/uncond across ranks.
        """
        dtype = self.dtype
        x_t = x_t.to(dtype)
        image_embeds, h_, w_ = self._dual_path_encode(x_t)

        t_vec = torch.full((x_t.shape[0],), float(t), device=x_t.device, dtype=torch.float32)
        time_embeds = self.time_embed(t_vec, dtype)  # (B, 2048) UN-projected
        time_embeds_proj = self.time_embed_proj(time_embeds)  # (B, 1536) sequence slot

        input_embeds = self._build_input_embeds(text_tokens, image_embeds, time_embeds_proj, modality_positions)
        full_attn_spans = [
            [(int(offset), int(offset + length)) for offset, length in modality_batch if int(length) > 0]
            for modality_batch in modality_positions
        ]
        out = self.showo(
            inputs_embeds=input_embeds,
            attention_mask=omni_mask.to(dtype),
            full_attn_spans=full_attn_spans,
            output_hidden_states=True,
            compute_logits=False,
        )
        last_hidden = out["hidden_states"][-1]

        last_hidden = self.diff_proj(last_hidden)
        position_ids = torch.arange(last_hidden.shape[1], device=last_hidden.device).unsqueeze(0)
        for layer in self.diffusion_head_a:
            last_hidden = layer(
                hidden_states=last_hidden,
                adaln_input=time_embeds,  # UN-projected 2048-d
                attention_mask=omni_mask.to(last_hidden.dtype),
                position_ids=position_ids,
                modality_positions=modality_positions,
                full_attn_spans=full_attn_spans,
            )[0]
        v_pred = self.diffusion_head_b(last_hidden, time_embeds, modality_positions)  # (B, S, p*p*c)

        rows = []
        for i, modality_batch in enumerate(modality_positions):
            for offset, length in modality_batch:
                off, ln = int(offset), int(length)
                if ln == 0:
                    break
                rows.append(v_pred[i, off : off + ln])
        v_pred_ = torch.stack(rows)
        if self.config.add_time_embeds:
            v_pred_ = v_pred_[:, 1:, :]  # drop the time-slot row
        return self._unpatchify(v_pred_, h_, w_)  # (B, C, h, w)

    # -----------------------------------------------------------------------
    # Request parsing / routing
    # -----------------------------------------------------------------------

    def _parse_request(self, req: DiffusionRequestBatch):
        first_prompt = req.prompts[0]
        prompt = first_prompt if isinstance(first_prompt, str) else (first_prompt.get("prompt") or "")
        extra_args = getattr(req.sampling_params, "extra_args", {}) or {}

        height = int(req.sampling_params.height) if req.sampling_params.height else DEFAULT_RESOLUTION
        width = int(req.sampling_params.width) if req.sampling_params.width else DEFAULT_RESOLUTION
        resolution = min(height, width)
        if height != width:
            logger.warning(
                "Show-o2 generates square images; using resolution %d for requested %dx%d", resolution, width, height
            )
        if resolution % 16:
            old = resolution
            resolution = max(16, round(resolution / 16) * 16)
            logger.warning("Resolution %d not divisible by 16, rounded to %d", old, resolution)

        grid = resolution // 16
        num_image_tokens = grid * grid + (1 if self.config.add_time_embeds else 0)
        max_seq_len = _MAX_SEQ_LEN.get(resolution, num_image_tokens + 4 + DEFAULT_TEXT_BUDGET)
        max_text_len = max_seq_len - num_image_tokens - 4

        return SimpleNamespace(
            first_prompt=first_prompt,
            prompt=prompt,
            extra_args=extra_args,
            resolution=resolution,
            grid=grid,
            num_image_tokens=num_image_tokens,
            max_seq_len=max_seq_len,
            max_text_len=max_text_len,
            num_steps=int(req.sampling_params.num_inference_steps or DEFAULT_NUM_INFERENCE_STEPS),
            guidance_scale=float(extra_args.get("guidance_scale", DEFAULT_GUIDANCE_SCALE)),
            time_shifting_factor=float(extra_args.get("time_shifting_factor", DEFAULT_TIME_SHIFTING_FACTOR)),
            seed=int(req.sampling_params.seed) if req.sampling_params.seed is not None else 42,
            max_new_tokens=int(
                extra_args.get("max_new_tokens", extra_args.get("max_tokens", DEFAULT_MMU_MAX_NEW_TOKENS))
            ),
            temperature=float(extra_args.get("temperature", 1.0)),
            top_k=int(extra_args.get("top_k", 1)),
            ignore_eos=bool(extra_args.get("ignore_eos", False)),
            past_key_values=getattr(req.sampling_params, "past_key_values", None),
            kv_aux_tensors=getattr(req.sampling_params, "kv_aux_tensors", None),
            cfg_text_past_key_values=getattr(req.sampling_params, "cfg_text_past_key_values", None),
            cfg_text_kv_aux_tensors=getattr(req.sampling_params, "cfg_text_kv_aux_tensors", None),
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

    @torch.inference_mode()
    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        parsed: list[tuple[Any, list[Image.Image] | None, list[str]]] = []
        for request in req.requests:
            single = DiffusionRequestBatch(requests=[request])
            p = self._parse_request(single)
            input_images = self._extract_input_images(p.first_prompt)
            modalities = p.first_prompt.get("modalities", []) if isinstance(p.first_prompt, dict) else []
            parsed.append((p, input_images, modalities))

        outputs: list[DiffusionOutput | None] = [None] * len(parsed)
        text_groups: dict[tuple[float, int, bool], list[tuple[int, Any]]] = {}
        image_groups: dict[tuple[int, int, float, float], list[tuple[int, Any]]] = {}
        for idx, (p, input_images, modalities) in enumerate(parsed):
            if "text" in modalities:
                if input_images is None:
                    key = (p.temperature, p.top_k, p.ignore_eos)
                    text_groups.setdefault(key, []).append((idx, p))
                else:
                    # The multimodal prefix has a bidirectional image span;
                    # retain the reference dense path rather than pretending
                    # it is a plain causal text batch.
                    outputs[idx] = self._forward_text(p, input_images)
                continue
            if input_images is not None:
                # Show-o2 has no img2img path; the only image-input mode is
                # understanding (img2text), which requires modalities=['text'].
                # The engine warmup carries a dummy image without modalities.
                logger.warning(
                    "Show-o2 has no image-editing (img2img) path; ignoring the provided image and "
                    "running text-to-image. Pass modalities=['text'] for image understanding."
                )
            if p.past_key_values is not None:
                prefix_len = int(p.past_key_values.key_cache[0].shape[0])
            else:
                prefix_len = len(self.tokenizer(p.prompt, add_special_tokens=False)["input_ids"])
            image_key = (p.resolution, p.num_steps, p.guidance_scale, p.time_shifting_factor, prefix_len)
            image_groups.setdefault(image_key, []).append((idx, p))

        for jobs in text_groups.values():
            group_outputs = self._forward_text_batch([p for _, p in jobs])
            for (idx, _), output in zip(jobs, group_outputs, strict=True):
                outputs[idx] = output

        for jobs in image_groups.values():
            group_outputs = self._forward_t2i_batch([p for _, p in jobs])
            for (idx, _), output in zip(jobs, group_outputs, strict=True):
                outputs[idx] = output

        assert all(output is not None for output in outputs)
        return [output for output in outputs if output is not None]

    # -----------------------------------------------------------------------
    # Text-to-image
    # -----------------------------------------------------------------------

    def _forward_t2i(self, p) -> DiffusionOutput:
        return self._forward_t2i_batch([p])[0]

    @staticmethod
    def _stack_transferred_prefixes(params: list[Any], role: str = "primary"):
        cache_attr = "past_key_values" if role == "primary" else f"{role}_past_key_values"
        aux_attr = "kv_aux_tensors" if role == "primary" else f"{role}_kv_aux_tensors"
        caches = [getattr(p, cache_attr, None) for p in params]
        aux = [getattr(p, aux_attr, None) or {} for p in params]
        if not all(caches) or not all("prefix_hidden_states" in item for item in aux):
            return None
        lengths = torch.tensor(
            [int(c.key_cache[0].shape[0]) for c in caches],
            device=caches[0].key_cache[0].device,
        )
        max_len = int(lengths.max().item())
        layers = []
        for layer_idx in range(len(caches[0].key_cache)):
            ks, vs = [], []
            for cache, length in zip(caches, lengths.tolist(), strict=True):
                k, v = cache.key_cache[layer_idx], cache.value_cache[layer_idx]
                pad = max_len - length
                if pad:
                    k = F.pad(k, (0, 0, 0, 0, 0, pad))
                    v = F.pad(v, (0, 0, 0, 0, 0, pad))
                ks.append(k)
                vs.append(v)
            layers.append((torch.stack(ks), torch.stack(vs)))  # B,L,Hkv,D
        hidden_size = aux[0]["prefix_hidden_states"].shape[-1]
        hidden = torch.zeros(
            (len(params), max_len, hidden_size),
            device=layers[0][0].device,
            dtype=aux[0]["prefix_hidden_states"].dtype,
        )
        for row, (item, length) in enumerate(zip(aux, lengths.tolist(), strict=True)):
            hidden[row, :length].copy_(item["prefix_hidden_states"][:length])
        return tuple(layers), hidden, lengths, max_len

    @staticmethod
    def _prefix_key_mask(lengths: torch.Tensor, max_len: int, query_len: int, dtype: torch.dtype):
        batch = lengths.shape[0]
        valid_prefix = torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]
        valid = torch.cat(
            (valid_prefix, torch.ones((batch, query_len), device=lengths.device, dtype=torch.bool)),
            dim=1,
        )
        mask = torch.zeros((batch, 1, query_len, max_len + query_len), device=lengths.device, dtype=dtype)
        return mask.masked_fill(~valid[:, None, None, :], torch.finfo(dtype).min)

    @staticmethod
    def _head_qkv(attn, hidden: torch.Tensor, position_ids: torch.Tensor):
        batch, length, _ = hidden.shape
        q = attn.q_proj(hidden).view(batch, length, attn.num_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hidden).view(batch, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(hidden).view(batch, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        if attn.qk_norm:
            q, k = attn.q_norm(q), attn.k_norm(k)
        cos, sin = attn.rotary_emb(v, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    def _build_head_prefix_cache(self, prefix_hidden: torch.Tensor, lengths: torch.Tensor, max_len: int):
        hidden = self.diff_proj(prefix_hidden)
        positions = torch.arange(max_len, device=hidden.device).unsqueeze(0).expand(hidden.shape[0], -1)
        caches = []
        for block in self.diffusion_head_a:
            residual = hidden
            normalized = block.input_layernorm(hidden)
            q, k, v = self._head_qkv(block.self_attn, normalized, positions)
            caches.append((k.detach(), v.detach()))
            out = block.self_attn.attn(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), None
            )
            out = block.self_attn.o_proj(out.reshape(hidden.shape[0], max_len, -1))
            hidden = residual + out
            hidden = hidden + block.mlp(block.post_attention_layernorm(hidden))
        return tuple(caches)

    def _build_local_prefix(self, params: list[Any], role: str = "primary"):
        token_lists = []
        for p in params:
            if role == "primary":
                token_lists.append(self.tokenizer(p.prompt, add_special_tokens=False)["input_ids"])
            else:
                token_lists.append([self.bos_id, self.boi_id])
        lengths = torch.tensor([len(ids) for ids in token_lists], device=self.device)
        if not torch.all(lengths == lengths[0]):
            raise ValueError("Show-o2 local-prefix debug requires homogeneous prefix lengths")
        tokens = torch.tensor(token_lists, device=self.device, dtype=torch.long)
        out = self.showo(
            input_ids=tokens,
            attention_mask=None,
            output_hidden_states=True,
            compute_logits=False,
            use_cache=True,
        )
        return out["past_key_values"], out["hidden_states"][-1], lengths, int(lengths[0])

    @staticmethod
    def _log_prefix_numeric_delta(remote, local, role: str) -> None:
        rows = []
        for layer_idx, ((remote_k, remote_v), (local_k, local_v)) in enumerate(
            zip(remote[0], local[0], strict=True)
        ):
            for kind, actual, expected in (("k", remote_k, local_k), ("v", remote_v, local_v)):
                a, b = actual.float(), expected.float()
                diff = a - b
                rmse = diff.square().mean().sqrt()
                denom = b.square().mean().sqrt().clamp_min(1e-12)
                cosine = F.cosine_similarity(a.flatten(), b.flatten(), dim=0)
                rows.append({
                    "layer": layer_idx, "kind": kind,
                    "mae": diff.abs().mean().item(),
                    "nrmse": (rmse / denom).item(),
                    "cosine": cosine.item(),
                    "remote_mean": a.mean().item(), "remote_std": a.std().item(),
                    "local_mean": b.mean().item(), "local_std": b.std().item(),
                })
        hidden_a, hidden_b = remote[1].float(), local[1].float()
        hidden_diff = hidden_a - hidden_b
        hidden_nrmse = hidden_diff.square().mean().sqrt() / hidden_b.square().mean().sqrt().clamp_min(1e-12)
        summary = {
            "role": role,
            "layers": len(remote[0]),
            "kv_mae_mean": float(np.mean([row["mae"] for row in rows])),
            "kv_nrmse_mean": float(np.mean([row["nrmse"] for row in rows])),
            "kv_nrmse_max": max(row["nrmse"] for row in rows),
            "kv_cosine_min": min(row["cosine"] for row in rows),
            "worst": max(rows, key=lambda row: row["nrmse"]),
            "hidden_mae": hidden_diff.abs().mean().item(),
            "hidden_nrmse": hidden_nrmse.item(),
            "hidden_cosine": F.cosine_similarity(hidden_a.flatten(), hidden_b.flatten(), dim=0).item(),
            "hidden_remote_std": hidden_a.std().item(),
            "hidden_local_std": hidden_b.std().item(),
        }
        logger.warning("SHOW PREFIX NUMERIC DELTA %s", json.dumps(summary, sort_keys=True))

    def _predict_noise_from_prefix(self, x_t: torch.Tensor, t: float, bundle):
        prefix_kv, prefix_hidden, lengths, max_len, head_prefix = bundle
        dtype = self.dtype
        x_t = x_t.to(dtype)
        image_embeds, h_, w_ = self._dual_path_encode(x_t)
        batch = x_t.shape[0]
        t_vec = torch.full((batch,), float(t), device=x_t.device, dtype=torch.float32)
        time_embeds = self.time_embed(t_vec, dtype)
        suffix = torch.cat((self.time_embed_proj(time_embeds).unsqueeze(1), image_embeds), dim=1)
        n_tokens = suffix.shape[1]
        positions = lengths[:, None] + torch.arange(n_tokens, device=x_t.device)[None, :]
        mask = self._prefix_key_mask(lengths, max_len, n_tokens, dtype)
        full_attn_spans = [[(max_len, max_len + n_tokens)] for _ in range(batch)]
        out = self.showo(
            inputs_embeds=suffix,
            attention_mask=mask,
            full_attn_spans=full_attn_spans,
            position_ids=positions,
            past_key_values=prefix_kv,
            output_hidden_states=True,
            compute_logits=False,
            use_cache=False,
        )
        hidden = self.diff_proj(out["hidden_states"][-1])
        head_mask = self._prefix_key_mask(lengths, max_len, n_tokens, hidden.dtype)
        for layer_idx, block in enumerate(self.diffusion_head_a):
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
                block.adaLN_modulation(time_embeds).chunk(6, dim=1)
            residual = hidden
            normalized = block.input_layernorm(hidden) * (1 + scale_msa[:, None]) + shift_msa[:, None]
            q, k, v = self._head_qkv(block.self_attn, normalized, positions)
            pk, pv = head_prefix[layer_idx]
            k_all, v_all = torch.cat((pk, k), dim=2), torch.cat((pv, v), dim=2)
            attn = block.self_attn.attn(
                q.transpose(1, 2),
                k_all.transpose(1, 2),
                v_all.transpose(1, 2),
                AttentionMetadata(attn_mask=head_mask, full_attn_spans=full_attn_spans),
            )
            attn = block.self_attn.o_proj(attn.reshape(batch, n_tokens, -1))
            hidden = residual + gate_msa[:, None] * attn
            residual = hidden
            normalized = block.post_attention_layernorm(hidden) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
            hidden = residual + gate_mlp[:, None] * block.mlp(normalized)
        final = self.diffusion_head_b
        shift, scale = final.adaLN_modulation(time_embeds).chunk(2, dim=1)
        velocity = final.linear(final.norm_final(hidden) * (1 + scale[:, None]) + shift[:, None])[:, 1:]
        return self._unpatchify(velocity, h_, w_)

    def _forward_t2i_batch_from_transferred_prefix(self, params: list[Any]) -> list[DiffusionOutput] | None:
        cond = self._stack_transferred_prefixes(params)
        if cond is None:
            return None
        first = params[0]
        uncond = self._stack_transferred_prefixes(params, "cfg_text") if first.guidance_scale > 0 else None
        if first.guidance_scale > 0 and uncond is None:
            return None
        prefix_debug = os.environ.get("VLLM_OMNI_SHOW_PREFIX_DEBUG")
        if prefix_debug in {"local", "compare"}:
            local_cond = self._build_local_prefix(params)
            local_uncond = self._build_local_prefix(params, "cfg_text") if first.guidance_scale > 0 else None
            self._log_prefix_numeric_delta(cond, local_cond, "primary")
            if uncond is not None and local_uncond is not None:
                self._log_prefix_numeric_delta(uncond, local_uncond, "cfg_text")
        if prefix_debug == "local":
            cond, uncond = local_cond, local_uncond
            logger.warning("SHOW PREFIX DEBUG: using DiT-local prefix; not valid for performance")
        cond = (*cond, self._build_head_prefix_cache(cond[1], cond[2], cond[3]))
        if uncond is not None:
            uncond = (*uncond, self._build_head_prefix_cache(uncond[1], uncond[2], uncond[3]))
        x = torch.cat(
            [
                torch.randn(
                    (1, self.config.image_latent_dim, p.grid * self.config.patch_size,
                     p.grid * self.config.patch_size),
                    generator=torch.Generator(self.device).manual_seed(p.seed),
                    device=self.device,
                    dtype=self.dtype,
                )
                for p in params
            ]
        ).float()
        ts = build_timesteps(first.num_steps, first.time_shifting_factor, device=self.device, dtype=torch.float32)
        for i in range(first.num_steps - 1):
            t, dt = float(ts[i]), (ts[i + 1] - ts[i]).item()
            positive = self._predict_noise_from_prefix(x, t, cond)
            if uncond is not None:
                negative = self._predict_noise_from_prefix(x, t, uncond)
                velocity = negative + first.guidance_scale * (positive - negative)
            else:
                velocity = positive
            x = x + velocity.float() * dt
        images = self._decode_latents_batch(x.to(self.dtype))
        logger.info(
            "Transferred-prefix text-to-image generation: batch=%d prefix_lens=%s",
            len(params),
            cond[2].tolist(),
        )
        return [DiffusionOutput(output=image, custom_output={}) for image in images]

    def _forward_t2i_batch(self, params: list[Any]) -> list[DiffusionOutput]:
        """Execute one model batch for requests with identical quality knobs."""
        if not params:
            return []
        transferred = self._forward_t2i_batch_from_transferred_prefix(params)
        if transferred is not None:
            return transferred
        device = self.device
        dtype = self.dtype
        cfg = self.config
        first = params[0]
        batch = len(params)

        tt, ttn, mp, mpn = _prepare_gen_input(
            [p.prompt for p in params],
            self.tokenizer,
            first.num_image_tokens,
            bos_id=self.bos_id,
            eos_id=self.eos_id,
            boi_id=self.boi_id,
            eoi_id=self.eoi_id,
            pad_id=self.pad_id,
            img_pad_id=self.img_pad_id,
            max_text_len=first.max_text_len,
            device=device,
        )
        seq_len = tt.shape[1]

        z = torch.cat(
            [
                torch.randn(
                    (1, cfg.image_latent_dim, first.grid * cfg.patch_size, first.grid * cfg.patch_size),
                    generator=torch.Generator(device).manual_seed(p.seed),
                    device=device,
                    dtype=dtype,
                )
                for p in params
            ],
            dim=0,
        )

        mask_cond = build_omni_attn_mask(batch, seq_len, mp, device, dtype)
        mask_uncond = build_omni_attn_mask(batch, seq_len, mpn, device, dtype)
        ts = build_timesteps(first.num_steps, first.time_shifting_factor, device=device, dtype=torch.float32)

        do_true_cfg = first.guidance_scale > 0
        x = z.float()  # ODE state kept fp32 across steps
        for i in range(first.num_steps - 1):
            dt = (ts[i + 1] - ts[i]).item()
            t = float(ts[i])
            positive_kwargs = dict(
                x_t=x.to(dtype),
                t=t,
                text_tokens=tt,
                modality_positions=mp,
                omni_mask=mask_cond,
            )
            negative_kwargs = dict(
                x_t=x.to(dtype),
                t=t,
                text_tokens=ttn,
                modality_positions=mpn,
                omni_mask=mask_uncond,
            )
            v = self.predict_noise_maybe_with_cfg(
                do_true_cfg=do_true_cfg,
                true_cfg_scale=first.guidance_scale,
                positive_kwargs=positive_kwargs,
                negative_kwargs=negative_kwargs,
                cfg_normalize=False,  # Show-o2 has NO cfg-norm
            )
            x = x + v.float() * dt

        images = self._decode_latents_batch(x.to(dtype))
        logger.info("Batched text-to-image generation: batch=%d", batch)
        return [DiffusionOutput(output=image, custom_output={}) for image in images]

    def _decode_latents(self, latents: torch.Tensor) -> Image.Image:
        return self._decode_latents_batch(latents)[0]

    def _decode_latents_batch(self, latents: torch.Tensor) -> list[Image.Image]:
        """Wan2.1 VAE decode -> uint8 PIL (denorm (x+1)/2*255)."""
        self._ensure_vae()
        samples = latents.unsqueeze(2)  # (B, C, 1, h, w)
        images = self.wan_vae.batch_decode(samples).squeeze(2)  # (B, 3, H, W) in [-1, 1]
        images = ((images.float() + 1.0) / 2.0 * 255.0).clamp(0, 255).to(torch.uint8)
        arr = images.permute(0, 2, 3, 1).cpu().numpy()  # BHWC
        return [Image.fromarray(np.ascontiguousarray(item)) for item in arr]

    # -----------------------------------------------------------------------
    # Understanding (img2text) / chat (text2text)
    # -----------------------------------------------------------------------

    @staticmethod
    def _image_transform(pil_image: Image.Image, resolution: int) -> torch.Tensor:
        """Port of datasets/utils.image_transform (Resize bicubic -> CenterCrop ->
        ToTensor -> Normalize(0.5))."""
        from torchvision import transforms

        t = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop((resolution, resolution)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        return t(pil_image)

    def _sample_next_token(self, logits: torch.Tensor, temperature: float, top_k: int) -> int:
        """Greedy when top_k <= 1 or temperature <= 0 (reference MMU default),
        else top-k sampling with temperature."""
        if top_k <= 1 or temperature <= 0:
            return int(logits.argmax(-1).item())
        logits = logits.float() / temperature
        k = min(top_k, logits.shape[-1])
        topv, topi = torch.topk(logits, k, dim=-1)
        probs = torch.softmax(topv, dim=-1)
        choice = torch.multinomial(probs, num_samples=1)
        return int(topi.gather(-1, choice).item())

    def _greedy_decode(self, input_embeds, image_offset, image_len, p) -> str:
        """Greedy/top-k decode over ``showo`` logits with a growing omni mask.

        image_len == 0 gives a pure causal mask (text2text)."""
        device = self.device
        dtype = self.dtype
        eos_id = self.tokenizer.eos_token_id
        modality = torch.tensor([[[image_offset, image_len]]], device=device)

        out_ids: list[int] = []
        for _ in range(p.max_new_tokens):
            length = input_embeds.shape[1]
            mask = build_omni_attn_mask(1, length, modality, device, dtype)
            out = self.showo(inputs_embeds=input_embeds, attention_mask=mask, compute_logits=False)
            last_hidden = out["last_hidden_state"][:, -1, :]
            logits = self.showo.compute_logits(last_hidden)  # (1, vocab), full 151669
            nxt = self._sample_next_token(logits[0], p.temperature, p.top_k)
            out_ids.append(nxt)
            if nxt == eos_id and not p.ignore_eos:
                break
            nxt_emb = self.showo.model.embed_tokens(torch.tensor([[nxt]], device=device)).to(dtype)
            input_embeds = torch.cat([input_embeds, nxt_emb], dim=1)

        return self.tokenizer.decode([t for t in out_ids if t != eos_id], skip_special_tokens=True)

    def _text_prompt_ids(self, prompt: str) -> list[int]:
        """Serialize a pure-text chat exactly like the reference path."""
        sys_ids = self.tokenizer(
            "system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False
        )["input_ids"]
        role_a = self.tokenizer("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        role_b = self.tokenizer("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        q_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        return (
            [self.bos_id]
            + sys_ids
            + role_a
            + q_ids
            + self.tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]
            + role_b
        )

    @staticmethod
    def _causal_padding_mask(valid_tokens: torch.Tensor, query_len: int, dtype: torch.dtype) -> torch.Tensor:
        """Build additive SDPA mask for right-padded prefill or cached decode."""
        batch, key_len = valid_tokens.shape
        if query_len == key_len:
            causal = torch.ones((query_len, key_len), device=valid_tokens.device, dtype=torch.bool).tril()
            allowed = valid_tokens[:, None, None, :] & causal[None, None, :, :]
        else:
            # Incremental decoding appends at the right edge; no future key is
            # present, so only the key-padding mask is required.
            allowed = valid_tokens[:, None, None, :].expand(batch, 1, query_len, key_len)
        mask = torch.zeros(allowed.shape, device=valid_tokens.device, dtype=dtype)
        return mask.masked_fill(~allowed, torch.finfo(dtype).min)

    @torch.inference_mode()
    def _forward_text_batch(self, params: list[Any]) -> list[DiffusionOutput]:
        """KV-cached request batch for pure text-to-text requests.

        Prompts are right padded for one prefill.  Padding keys are masked;
        per-request position ids continue from the true prompt length, so
        batching does not change the token sequence seen by any request.
        """
        if not params:
            return []
        device = self.device
        dtype = self.dtype
        token_lists = [self._text_prompt_ids(p.prompt) for p in params]
        lengths = torch.tensor([len(ids) for ids in token_lists], device=device, dtype=torch.long)
        max_prompt = int(lengths.max().item())
        batch = len(params)

        input_ids = torch.full((batch, max_prompt), self.pad_id, device=device, dtype=torch.long)
        valid = torch.zeros((batch, max_prompt), device=device, dtype=torch.bool)
        for row, ids in enumerate(token_lists):
            n = len(ids)
            input_ids[row, :n] = torch.tensor(ids, device=device, dtype=torch.long)
            valid[row, :n] = True

        position_ids = torch.arange(max_prompt, device=device, dtype=torch.long).unsqueeze(0).expand(batch, -1)
        prefill_mask = self._causal_padding_mask(valid, max_prompt, dtype)
        out = self.showo(
            input_ids=input_ids,
            attention_mask=prefill_mask,
            position_ids=position_ids,
            compute_logits=False,
            use_cache=True,
        )
        rows = torch.arange(batch, device=device)
        last_hidden = out["last_hidden_state"][rows, lengths - 1]
        logits = self.showo.compute_logits(last_hidden)
        past_key_values = out["past_key_values"]

        generated: list[list[int]] = [[] for _ in params]
        active_indices = list(range(batch))

        def sample(logit_rows: torch.Tensor, active_params: list[Any]) -> torch.Tensor:
            tokens = torch.empty(len(active_params), device=device, dtype=torch.long)
            for row, p in enumerate(active_params):
                tokens[row] = self._sample_next_token(logit_rows[row], p.temperature, p.top_k)
            return tokens

        next_tokens = sample(logits, params)
        max_new_tokens = max(p.max_new_tokens for p in params)
        for step in range(max_new_tokens):
            keep_rows: list[int] = []
            for active_row, original_row in enumerate(active_indices):
                p = params[original_row]
                token = int(next_tokens[active_row].item())
                generated[original_row].append(token)
                if token == self.eos_id and not p.ignore_eos:
                    continue
                if step + 1 < p.max_new_tokens:
                    keep_rows.append(active_row)
            if not keep_rows:
                break

            keep = torch.tensor(keep_rows, device=device, dtype=torch.long)
            active_indices = [active_indices[row] for row in keep_rows]
            valid = valid.index_select(0, keep)
            lengths = lengths.index_select(0, keep)
            next_tokens = next_tokens.index_select(0, keep)
            past_key_values = tuple(
                (key.index_select(0, keep), value.index_select(0, keep))
                for key, value in past_key_values
            )

            valid = torch.cat(
                (valid, torch.ones((len(active_indices), 1), device=device, dtype=torch.bool)),
                dim=1,
            )
            cached_mask = self._causal_padding_mask(valid, 1, dtype)
            decode_positions = (lengths + step).unsqueeze(1)
            decode_ids = next_tokens.unsqueeze(1)
            out = self.showo(
                input_ids=decode_ids,
                attention_mask=cached_mask,
                position_ids=decode_positions,
                compute_logits=False,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out["past_key_values"]
            logits = self.showo.compute_logits(out["last_hidden_state"][:, -1])
            next_tokens = sample(logits, [params[row] for row in active_indices])

        results: list[DiffusionOutput] = []
        for ids in generated:
            text_output = self.tokenizer.decode(
                [token for token in ids if token != self.eos_id],
                skip_special_tokens=True,
            )
            results.append(DiffusionOutput(output=text_output, custom_output={"text_output": text_output}))
        logger.info("Batched cached text generation: batch=%d, tokens=%d", batch, sum(map(len, generated)))
        return results

    @torch.inference_mode()
    def _forward_text(self, p, input_images) -> DiffusionOutput:
        """Text output path for img2text (MMU) and text2text."""
        device = self.device
        dtype = self.dtype

        sys_ids = self.tokenizer("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
        role_a = self.tokenizer("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        role_b = self.tokenizer("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        q_ids = self.tokenizer(p.prompt, add_special_tokens=False)["input_ids"]

        if input_images is not None:
            # --- MMU: VAE-encode the image, dual-path encode, pack with time slot ---
            self._ensure_vae()
            resolution = DEFAULT_RESOLUTION
            grid = resolution // 16
            num_mmu_image_tokens = grid * grid + (1 if self.config.add_time_embeds else 0)

            if len(input_images) > 1:
                logger.warning("Show-o2 MMU uses a single image; ignoring %d extra image(s)", len(input_images) - 1)
            img = self._image_transform(input_images[0], resolution).to(device).unsqueeze(0)  # (1,3,H,W)
            image_latents = self.wan_vae.sample(img.unsqueeze(2), deterministic=True).squeeze(2).to(dtype)
            image_embeds, _, _ = self._dual_path_encode(image_latents)  # (1, 729, hidden)

            text_a = torch.tensor([self.bos_id] + sys_ids + role_a, device=device)[None, :]
            text_b = torch.tensor([self.boi_id, self.eoi_id] + q_ids + role_b, device=device)[None, :]
            emb_a = self.showo.model.embed_tokens(text_a)
            emb_b = self.showo.model.embed_tokens(text_b)

            if self.config.add_time_embeds:
                te = self.time_embed(torch.tensor([1.0], device=device), emb_a.dtype)  # t=1.0 (clean)
                te = self.time_embed_proj(te)
                input_embeds = torch.cat([emb_a, emb_b[:, :1], te[None], image_embeds, emb_b[:, 1:]], dim=1)
                image_offset = text_a.shape[1] + 2
            else:
                input_embeds = torch.cat([emb_a, emb_b[:, :1], image_embeds, emb_b[:, 1:]], dim=1)
                image_offset = text_a.shape[1] + 1
            input_embeds = input_embeds.to(dtype)
            text_output = self._greedy_decode(input_embeds, image_offset, num_mmu_image_tokens, p)
        else:
            # --- text2text: plain Qwen2.5 chat, causal mask ---
            ids = [self.bos_id] + sys_ids + role_a + q_ids
            ids += self.tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"] + role_b
            # role_a ends with "user\n" and role_b starts with "\n<|im_start|>",
            # matching the reference chat template exactly:
            #   <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n
            input_ids = torch.tensor(ids, device=device)[None, :]
            input_embeds = self.showo.model.embed_tokens(input_ids).to(dtype)
            text_output = self._greedy_decode(input_embeds, 0, 0, p)

        logger.info("Text generation: %d chars", len(text_output))
        return DiffusionOutput(
            output=text_output,
            custom_output={"text_output": text_output},
        )

    # -----------------------------------------------------------------------
    # Weight loading
    # -----------------------------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights, fusing only the native Qwen2.5 backbone projections.

        The backbone (``showo.model``) uses vLLM ``QKVParallelLinear`` /
        ``MergedColumnParallelLinear``, so its ``q/k/v_proj`` and ``gate/up_proj``
        (weights *and* biases) fold into fused params via ``stacked_params_mapping``.
        Everything else — the diffusion head (which keeps separate q/k/v/o_proj),
        the SigLIP encoder (``out_proj``), the patch/pos/fusion/time embedders and
        ``lm_head`` — loads 1:1. The fusion only fires where the fused param
        exists; for the diffusion head / SigLIP the stacked name is absent so the
        loop falls through to a direct copy.

        Not in the checkpoint: ``wan_vae.*`` (separate .pth), rotary ``inv_freq``
        buffers, and the ``VocabParallelEmbedding``/``ParallelLMHead`` vocab
        padding rows — handled by the vLLM weight_loader / skipped silently.
        """
        stacked_params_mapping = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            if name.startswith("wan_vae."):
                continue

            loaded = False
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                stacked_name = name.replace(weight_name, param_name)
                if stacked_name not in params_dict:
                    # Not a fused param here (e.g. diffusion head / SigLIP q_proj).
                    break
                param = params_dict[stacked_name]
                weight_loader = getattr(param, "weight_loader", None)
                if weight_loader is not None:
                    weight_loader(param, loaded_weight, shard_id)
                else:
                    param.data.copy_(loaded_weight)
                loaded_params.add(stacked_name)
                loaded = True
                break
            if loaded:
                continue

            if name not in params_dict:
                # buffers (rotary inv_freq etc.) / unexpected extras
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


__all__ = ["ShowO2Pipeline", "get_show_o2_post_process_func"]
