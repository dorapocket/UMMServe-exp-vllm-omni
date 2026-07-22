# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native vLLM-Omni LLaMA backbone for JanusFlow-1.3B.

JanusFlow's LLM is a plain LLaMA-1.3B (24 layers, hidden 2048, 16 heads /
16 KV heads == NO GQA, head_dim 128, intermediate 5632, rope_theta 10000,
rms_eps 1e-6, silu, untied lm_head, vocab 102400). Unlike SenseNova-U1 there
is no MoT branch, no qk-norm, and no 3D RoPE — image-token attention is plain
causal (the caller supplies an explicit additive 4-D mask).

This module rebuilds the backbone from vLLM tensor-parallel primitives instead
of HF ``LlamaForCausalLM``:
- ``QKVParallelLinear``            fused q/k/v projection (no bias)
- ``RowParallelLinear``           o_proj / down_proj (no bias)
- ``MergedColumnParallelLinear``  fused gate+up projection (no bias)
- ``VocabParallelEmbedding`` / ``ParallelLMHead``
- ``LogitsProcessor``             TP all-gather of vocab-sharded logits
- ``vllm_omni.diffusion.attention.layer.Attention`` fed an
  ``AttentionMetadata(attn_mask=<4-D additive float>)`` (SDPA backend).

Rectified-flow denoise remains a dense full-sequence forward.  The text-serving
path may additionally pass per-layer KV tensors for incremental decoding.
Position ids are plain ``arange(S)`` for dense calls; cached calls supply their
request-local positions explicitly.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
from transformers.activations import ACT2FN
from transformers.models.llama.modeling_llama import LlamaRMSNorm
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
# RoPE (standard LLaMA / GPT-NeoX style, head_dim=128, theta=10000)
# ---------------------------------------------------------------------------


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_bshd(q, k, cos, sin):
    """Apply RoPE to ``[B, S, H, D]`` q/k with ``[B, S, D]`` cos/sin."""
    cos = cos.unsqueeze(2)  # (B, S, 1, D)
    sin = sin.unsqueeze(2)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class JanusFlowRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        # position_ids: (B, S)
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------


class JanusFlowMLP(nn.Module):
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
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        x = self.act_fn(gate) * up
        x, _ = self.down_proj(x)
        return x


# ---------------------------------------------------------------------------
# Attention (plain causal, explicit additive 4-D mask, no qk-norm, no GQA)
# ---------------------------------------------------------------------------


class JanusFlowAttention(nn.Module):
    def __init__(self, config, layer_idx: int, quant_config=None, prefix: str = ""):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        self.head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Local (TP-sharded) head counts.
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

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
        cos,
        sin,
        attn_mask,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        B, S, _ = hidden_states.shape
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = q.view(B, S, self.num_heads, self.head_dim)
        k = k.view(B, S, self.num_kv_heads, self.head_dim)
        v = v.view(B, S, self.num_kv_heads, self.head_dim)

        q, k = apply_rotary_pos_emb_bshd(q, k, cos, sin)  # [B, S, H, D]

        if past_key_value is not None:
            past_key, past_value = past_key_value
            k = torch.cat((past_key, k), dim=1)
            v = torch.cat((past_value, v), dim=1)

        md = None
        if attn_mask is not None:
            # JanusFlow attention is plain causal.  Its 4-D additive masks
            # contain no query-dependent structure beyond causality, so the
            # final query row exactly recovers the per-request valid-key mask.
            # Keeping that mask 2-D lets vLLM-Omni's native FlashAttention
            # backend use its varlen kernel for padded request batches.
            if attn_mask.ndim == 4:
                attn_mask = attn_mask[:, 0, -1, :]
            if attn_mask.is_floating_point():
                attn_mask = attn_mask == 0
            md = AttentionMetadata(attn_mask=attn_mask)
        attn_output = self.attn(q, k, v, md)  # [B, S, H, D]
        attn_output = attn_output.reshape(B, S, -1)
        attn_output, _ = self.o_proj(attn_output)
        present = (k, v) if use_cache else None
        return attn_output, present


# ---------------------------------------------------------------------------
# Decoder layer / model / ForCausalLM
# ---------------------------------------------------------------------------


class JanusFlowDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int, quant_config=None, prefix: str = ""):
        super().__init__()
        self.self_attn = JanusFlowAttention(config, layer_idx, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        self.mlp = JanusFlowMLP(
            config.hidden_size,
            config.intermediate_size,
            getattr(config, "hidden_act", "silu"),
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        cos,
        sin,
        attn_mask,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, present = self.self_attn(
            hidden_states,
            cos,
            sin,
            attn_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states, present


class JanusFlowModel(nn.Module):
    def __init__(self, config, quant_config=None, prefix: str = ""):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            [
                JanusFlowDecoderLayer(config, i, quant_config=quant_config, prefix=f"{prefix}.layers.{i}")
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        self.rotary_emb = JanusFlowRotaryEmbedding(head_dim, base=getattr(config, "rope_theta", 10000.0))

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
    ):
        """Dense or cached forward.

        inputs_embeds: (B, S, H).
        attention_mask: optional additive 4-D float mask (B|1, 1, S, S). When
        None a plain causal mask is synthesized.
        """
        B, S, _ = inputs_embeds.shape
        if position_ids is None:
            position_ids = torch.arange(S, device=inputs_embeds.device).unsqueeze(0).expand(B, S)
        cos, sin = self.rotary_emb(inputs_embeds, position_ids)

        if attention_mask is None:
            causal = torch.full((S, S), float("-inf"), device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            causal = torch.triu(causal, diagonal=1)
            attention_mask = causal.view(1, 1, S, S)

        hidden_states = inputs_embeds
        present_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
        for layer_idx, layer in enumerate(self.layers):
            layer_past = None if past_key_values is None else past_key_values[layer_idx]
            hidden_states, present = layer(
                hidden_states,
                cos,
                sin,
                attention_mask,
                past_key_value=layer_past,
                use_cache=use_cache,
            )
            if use_cache:
                assert present is not None
                present_key_values += (present,)
        return self.norm(hidden_states), (present_key_values if use_cache else None)


class JanusFlowForCausalLM(nn.Module):
    def __init__(self, config, quant_config=None, prefix: str = "language_model"):
        super().__init__()
        self.config = config
        self.model = JanusFlowModel(config, quant_config=quant_config, prefix=f"{prefix}.model")
        self.vocab_size = config.vocab_size
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, prefix=f"{prefix}.lm_head")
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    def forward(
        self,
        inputs_embeds,
        attention_mask=None,
        compute_logits: bool = False,
        position_ids=None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        hidden_states, present_key_values = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.compute_logits(hidden_states) if compute_logits else None
        return SimpleNamespace(
            hidden_states=hidden_states,
            logits=logits,
            past_key_values=present_key_values,
        )
