# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Qwen2.5-1.5B backbone for Show-o2, built from vLLM tensor-parallel
layers + vllm_omni's diffusion ``Attention``.

This replaces the earlier hand-rolled eager port. It mirrors the SenseNova-U1
transformer template but is *simpler*: plain Qwen2.5 (no Mixture-of-Tokenizers
dual path, no qk-norm), with the two Qwen2-specific quirks kept intact:

* Q/K/V projections **carry a bias** (fused into ``QKVParallelLinear``); the
  output/MLP projections do not.
* 1-D (non-mRoPE) rotary embedding with ``rope_theta = 1e6``.

Native components used:
- ``QKVParallelLinear``          fused q/k/v (with bias)
- ``RowParallelLinear``          o_proj / down_proj
- ``MergedColumnParallelLinear`` fused gate/up
- ``VocabParallelEmbedding``     token embeddings (vocab 151669)
- ``ParallelLMHead`` + ``LogitsProcessor``  understanding / chat head
- ``vllm_omni.diffusion.attention.layer.Attention``  the attention op, fed a
  4-D additive omni mask via ``AttentionMetadata(attn_mask=...)``.

The packed ``[text, time-slot, image]`` sequence and the 4-D omni mask (text
causal + image span bidirectional) are built by the pipeline and passed in as
``inputs_embeds`` / ``attention_mask``.  The text-serving path may also pass
per-layer KV tensors for incremental decoding; diffusion calls remain
stateless and use the same dense forward as before.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
class ShowO2Qwen2Config:
    """Plain config namespace for the backbone (values from config.json llm_config)."""

    def __init__(
        self,
        vocab_size: int = 151669,
        hidden_size: int = 1536,
        intermediate_size: int = 8960,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 2,
        hidden_act: str = "silu",
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1000000.0,
        max_position_embeddings: int = 32768,
        tie_word_embeddings: bool = False,
        attention_bias: bool = True,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.tie_word_embeddings = tie_word_embeddings
        self.attention_bias = attention_bias
        self.head_dim = hidden_size // num_attention_heads


@dataclass
class ShowO2ModelOutput:
    last_hidden_state: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...] | None = None
    past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None


# ---------------------------------------------------------------------------
# Norm / RoPE (vendored — matches Qwen2 defaults exactly)
# ---------------------------------------------------------------------------
class Qwen2RMSNorm(nn.Module):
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


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen2RotaryEmbedding(nn.Module):
    """Default (unscaled) 1-D RoPE, rope_theta from config (1e6 for Show-o2)."""

    def __init__(self, config: ShowO2Qwen2Config, device=None):
        super().__init__()
        dim = config.head_dim
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_scaling = 1.0

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# MLP (fused gate/up via MergedColumnParallelLinear)
# ---------------------------------------------------------------------------
class ShowO2MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, hidden_act="silu", quant_config=None, prefix=""):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        from transformers.activations import ACT2FN

        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        x = self.act_fn(gate) * up
        x, _ = self.down_proj(x)
        return x


# ---------------------------------------------------------------------------
# Attention (fused QKV with bias; GQA via vllm_omni Attention)
# ---------------------------------------------------------------------------
class ShowO2Attention(nn.Module):
    def __init__(self, config: ShowO2Qwen2Config, layer_idx: int, quant_config=None, prefix: str = ""):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        bias = config.attention_bias  # Qwen2: True for q/k/v

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,  # Qwen2 o_proj has no bias
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Local (TP-sharded) head counts
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # vllm_omni native backend. Mixed causal/image-bidirectional attention
        # is expressed through full-attention spans so FlashAttention remains
        # on the performance path.
        self.attn = Attention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            causal=True,
            softmax_scale=self.scaling,
            num_kv_heads=self.num_kv_heads,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        full_attn_spans=None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        input_shape = hidden_states.shape[:-1]  # (B, S)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = q.view(*input_shape, self.num_heads, self.head_dim)
        k = k.view(*input_shape, self.num_kv_heads, self.head_dim)
        v = v.view(*input_shape, self.num_kv_heads, self.head_dim)

        # RoPE on [B, H, S, D]
        cos, sin = position_embeddings
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        q = q.transpose(1, 2).contiguous()  # -> [B, S, H, D]
        k = k.transpose(1, 2).contiguous()
        v = v.contiguous()

        if past_key_value is not None:
            past_key, past_value = past_key_value
            k = torch.cat((past_key, k), dim=1)
            v = torch.cat((past_value, v), dim=1)

        if attention_mask is not None and attention_mask.is_floating_point() and attention_mask.dtype != q.dtype:
            attention_mask = attention_mask.to(q.dtype)
        attn_metadata = (
            AttentionMetadata(attn_mask=attention_mask, full_attn_spans=full_attn_spans)
            if attention_mask is not None or full_attn_spans is not None
            else None
        )
        attn_output = self.attn(q, k, v, attn_metadata)  # [B, S, H, D]

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output, _ = self.o_proj(attn_output)
        present = (k, v) if use_cache else None
        return attn_output, present


# ---------------------------------------------------------------------------
# Decoder layer / model / ForCausalLM
# ---------------------------------------------------------------------------
class ShowO2DecoderLayer(nn.Module):
    def __init__(self, config: ShowO2Qwen2Config, layer_idx: int, quant_config=None, prefix: str = ""):
        super().__init__()
        self.self_attn = ShowO2Attention(config, layer_idx, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        self.mlp = ShowO2MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        full_attn_spans=None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, present = self.self_attn(
            hidden_states,
            position_embeddings,
            attention_mask,
            full_attn_spans=full_attn_spans,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, present


class ShowO2Model(nn.Module):
    def __init__(self, config: ShowO2Qwen2Config, quant_config=None, prefix: str = ""):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            [
                ShowO2DecoderLayer(config, i, quant_config=quant_config, prefix=f"{prefix}.layers.{i}")
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        output_hidden_states: bool = False,
        full_attn_spans=None,
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
    ) -> ShowO2ModelOutput:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states: tuple[torch.Tensor, ...] = ()
        present_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
        for layer_idx, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            layer_past = None if past_key_values is None else past_key_values[layer_idx]
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                attention_mask,
                full_attn_spans=full_attn_spans,
                past_key_value=layer_past,
                use_cache=use_cache,
            )
            if use_cache:
                assert present is not None
                present_key_values += (present,)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return ShowO2ModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states if output_hidden_states else None,
            past_key_values=present_key_values if use_cache else None,
        )


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, config: ShowO2Qwen2Config, quant_config=None, prefix: str = ""):
        super().__init__()
        self.config = config
        self.model = ShowO2Model(config, quant_config=quant_config, prefix=f"{prefix}.model" if prefix else "model")
        self.vocab_size = config.vocab_size
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.lm_head" if prefix else "lm_head",
        )
        # Handles the TP all-gather + slice back to org vocab (151669).
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Full-vocab logits for the (2-D or 3-D) hidden states."""
        return self.logits_processor(self.lm_head, hidden_states)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        output_hidden_states: bool = False,
        compute_logits: bool = True,
        full_attn_spans=None,
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
    ) -> dict:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
            full_attn_spans=full_attn_spans,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.compute_logits(out.last_hidden_state) if compute_logits else None
        return {
            "logits": logits,
            "last_hidden_state": out.last_hidden_state,
            "hidden_states": out.hidden_states,
            "past_key_values": out.past_key_values,
        }

    def get_input_embeddings(self):
        return self.model.embed_tokens


__all__ = ["ShowO2Qwen2Config", "Qwen2ForCausalLM", "ShowO2Model", "Qwen2RMSNorm"]
