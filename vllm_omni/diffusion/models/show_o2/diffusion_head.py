"""Show-o2 diffusion head — the one genuinely-new module (vendored, byte-parity).

Show-o2 predicts the rectified-flow velocity with a *second* transformer stack
that runs on the full ``[text, image]`` sequence AFTER the Qwen2.5 backbone:

    diff_proj(llm_hidden) -> 10 x ModulatedAttentionBlock(adaLN=time) -> FinalLayer -> v

This file is a faithful, self-contained port of the reference
``reference/Show-o/show-o2/models/modules.py`` classes used by the head
(``DiffusionHeadConfig`` / ``ModulatedAttentionBlock`` / ``FinalLayer`` /
``TimestepEmbedder`` / GQA ``SdpaAttention`` with qk-norm / llama3 RoPE).

Design constraints (see docs/SHOWO2_INTEGRATION_DESIGN.md §3.6, §4):
* NO dependency on transformers internals whose API drifts across versions — the
  llama3 RoPE init is vendored inline so plugin-venv (transformers 5.12) output
  matches the reference-venv (transformers 4.47) bit-for-bit.
* Head geometry is FIXED (never parameterised): hidden=2048, head_dim=64,
  heads=32, kv_heads=8, intermediate=8192, rope_theta=5e5 llama3, qk_norm=True,
  10 layers. ``DiffusionHeadConfig()`` in the reference is called with no args
  (modeling:93), so these constants are load-bearing.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention


# ---------------------------------------------------------------------------
# Config (fixed geometry — mirrors modules.py:72-95)
# ---------------------------------------------------------------------------
class DiffusionHeadConfig:
    def __init__(self, hidden_size: int = 2048, head_dim: int = 64, intermediate_size: int = 8192):
        self.attn_implementation = "sdpa"
        self.max_position_embeddings = 131072
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = 32
        self.num_key_value_heads = 8
        self.hidden_act = "silu"
        self.rms_norm_eps = 1e-05
        self.mlp_bias = False
        self.head_dim = head_dim
        self.attention_bias = False
        self.attention_dropout = 0.0
        self.rope_theta = 500000.0
        self.rope_scaling = {
            "factor": 32.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        }
        self.qk_norm = True


# ---------------------------------------------------------------------------
# Primitives (byte-parity copies of modules.py)
# ---------------------------------------------------------------------------
def modulate(x, shift, scale):
    input_dtype = x.dtype
    x = x.to(torch.float32)
    shift = shift.to(torch.float32)
    scale = scale.to(torch.float32)
    if len(x.shape) != len(shift.shape):
        return (x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)).to(input_dtype)
    return (x * (1 + scale) + shift).to(input_dtype)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class MLP(nn.Module):
    def __init__(self, config: DiffusionHeadConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)
        self.act_fn = F.silu  # hidden_act == 'silu'

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _llama3_inv_freq(config: DiffusionHeadConfig, device=None):
    """Vendored copy of transformers' ``_compute_llama3_parameters`` so the RoPE
    init is identical regardless of the installed transformers version. Returns
    ``(inv_freq, attention_scaling)``."""
    base = config.rope_theta
    dim = config.head_dim
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))

    sc = config.rope_scaling
    factor = sc["factor"]
    low_freq_factor = sc["low_freq_factor"]
    high_freq_factor = sc["high_freq_factor"]
    old_context_len = sc["original_max_position_embeddings"]

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor

    wavelen = 2 * math.pi / inv_freq
    inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed_inv_freq = (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)
    return inv_freq_llama, 1.0


class RotaryEmbedding(nn.Module):
    """llama3-scaled RoPE, matching modules.py:255-339 (default/llama3 branch)."""

    def __init__(self, config: DiffusionHeadConfig, device=None):
        super().__init__()
        self.config = config
        inv_freq, self.attention_scaling = _llama3_inv_freq(config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class SdpaAttention(nn.Module):
    """GQA attention (32 q / 8 kv, head_dim 64) with qk-norm + llama3 RoPE.

    Port of modules.py:354-577, but the attention *op* is now
    ``vllm_omni.diffusion.attention.layer.Attention`` (forced to the SDPA
    backend so the 4-D additive omni mask is honored; GQA handled natively via
    the real ``num_kv_heads`` + SDPA ``enable_gqa``). The qk-norm, llama3-scaled
    RoPE and adaLN wiring stay Show-o2-specific and unchanged.
    """

    def __init__(self, config: DiffusionHeadConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        self.qk_norm = bool(getattr(config, "qk_norm", False))
        if self.qk_norm:
            self.q_norm = RMSNorm(config.hidden_size // self.num_heads)
            self.k_norm = RMSNorm(config.hidden_size // self.num_heads)

        self.rotary_emb = RotaryEmbedding(config=config)

        # vllm_omni native attention backend; mixed causal/full semantics are
        # passed as spans to its piecewise FlashAttention path.
        self.attn = Attention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            causal=True,
            softmax_scale=self.head_dim**-0.5,
            num_kv_heads=self.num_key_value_heads,
            prefix=f"diffusion_head.{layer_idx}.attn" if layer_idx is not None else "diffusion_head.attn",
        )

    def forward(
        self, hidden_states, attention_mask=None, position_ids=None,
        position_embeddings=None, full_attn_spans=None
    ):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # [B, H, S, D] -> [B, S, H, D] for vllm_omni Attention; keep KV at 8 heads
        # and let SDPA's enable_gqa broadcast (no manual repeat_kv).
        query_states = query_states.transpose(1, 2).to(value_states.dtype).contiguous()
        key_states = key_states.transpose(1, 2).to(value_states.dtype).contiguous()
        value_states = value_states.transpose(1, 2).contiguous()

        if (
            attention_mask is not None
            and attention_mask.is_floating_point()
            and attention_mask.dtype != query_states.dtype
        ):
            attention_mask = attention_mask.to(query_states.dtype)
        attn_metadata = (
            AttentionMetadata(attn_mask=attention_mask, full_attn_spans=full_attn_spans)
            if attention_mask is not None or full_attn_spans is not None
            else None
        )
        attn_output = self.attn(query_states, key_states, value_states, attn_metadata)  # [B, S, H, D]
        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        return self.o_proj(attn_output)


class ModulatedAttentionBlock(nn.Module):
    """adaLN-Zero DiT block that modulates ONLY the image positions
    (modules.py:109-218)."""

    def __init__(self, config: DiffusionHeadConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = SdpaAttention(config=config, layer_idx=layer_idx)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.hidden_size, 6 * config.hidden_size, bias=True),
        )

    def forward(self, hidden_states, adaln_input, attention_mask=None, position_ids=None,
                position_embeddings=None, modality_positions=None, full_attn_spans=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(adaln_input).chunk(6, dim=1)

        # Only the image spans are modulated; text spans use identity (shift=0,
        # scale=0, gate=1) — see modules.py:170-184.
        shift_msa_new = torch.zeros_like(hidden_states)
        scale_msa_new = torch.zeros_like(hidden_states)
        gate_msa_new = torch.ones_like(hidden_states)
        shift_mlp_new = torch.zeros_like(hidden_states)
        scale_mlp_new = torch.zeros_like(hidden_states)
        gate_mlp_new = torch.ones_like(hidden_states)
        for i, modality_batch in enumerate(modality_positions):
            for j, (offset, length) in enumerate(modality_batch):
                idx = i * modality_positions.size(1) + j
                shift_msa_new[i, offset: offset + length] = shift_msa[idx]
                scale_msa_new[i, offset: offset + length] = scale_msa[idx]
                gate_msa_new[i, offset: offset + length] = gate_msa[idx]
                shift_mlp_new[i, offset: offset + length] = shift_mlp[idx]
                scale_mlp_new[i, offset: offset + length] = scale_mlp[idx]
                gate_mlp_new[i, offset: offset + length] = gate_mlp[idx]

        residual = hidden_states
        hidden_states = modulate(self.input_layernorm(hidden_states), shift_msa_new, scale_msa_new)
        hidden_states = self.self_attn(
            hidden_states=hidden_states, attention_mask=attention_mask,
            position_ids=position_ids, position_embeddings=position_embeddings,
            full_attn_spans=full_attn_spans,
        )
        hidden_states = residual + gate_msa_new * hidden_states

        residual = hidden_states
        hidden_states = modulate(self.post_attention_layernorm(hidden_states), shift_mlp_new, scale_mlp_new)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + gate_mlp_new * hidden_states
        return (hidden_states,)


class TimestepEmbedder(nn.Module):
    """Scalar timestep -> vector (modules.py:737-775)."""

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        # arange built directly on t's device (was CPU→.to(device)): byte-identical
        # values, but avoids a CPU→GPU copy that aborts CUDA-graph capture.
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t, dtype):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(dtype)
        return self.mlp(t_freq)


class FinalLayer(nn.Module):
    """Final DiT layer -> patchified velocity (modules.py:778-806)."""

    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x, adaln_input, modality_positions):
        shift, scale = self.adaLN_modulation(adaln_input).chunk(2, dim=1)
        shift_new = torch.zeros_like(x)
        scale_new = torch.zeros_like(x)
        for i, modality_batch in enumerate(modality_positions):
            for j, (offset, length) in enumerate(modality_batch):
                idx = i * modality_positions.size(1) + j
                shift_new[i, offset: offset + length] = shift[idx]
                scale_new[i, offset: offset + length] = scale[idx]
        x = modulate(self.norm_final(x), shift_new, scale_new)
        return self.linear(x)


__all__ = [
    "DiffusionHeadConfig",
    "ModulatedAttentionBlock",
    "FinalLayer",
    "TimestepEmbedder",
    "SdpaAttention",
    "RMSNorm",
    "modulate",
]
