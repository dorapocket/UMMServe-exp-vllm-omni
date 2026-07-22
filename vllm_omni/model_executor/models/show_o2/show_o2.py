"""AR stage for the native vLLM-Omni Show-o2 split pipeline.

Only the Qwen2.5 backbone is resident in this stage.  The diffusion modules
remain owned by the downstream vLLM-Omni diffusion engine.  Besides normal
vLLM paged KV, the model records the final prefix hidden states so the
downstream diffusion head does not need to recompute the prefix.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import torch
from transformers import Qwen2Config
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.sequence import IntermediateTensors


class OmniShowO2ForConditionalGeneration(torch.nn.Module, SupportsPP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        top = vllm_config.model_config.hf_config
        raw = getattr(top, "llm_config")
        llm_config = raw if isinstance(raw, Qwen2Config) else Qwen2Config(**(raw.to_dict() if hasattr(raw, "to_dict") else raw))
        llm_vllm_config = vllm_config.with_hf_config(llm_config, architectures=["Qwen2ForCausalLM"])
        self.showo = Qwen2ForCausalLM(vllm_config=llm_vllm_config, prefix="showo")
        self.make_empty_intermediate_tensors = self.showo.make_empty_intermediate_tensors
        self._runner_layout: list[tuple[str, int]] = []
        self._prefix_hidden: dict[str, torch.Tensor] = {}

    def get_language_model(self) -> torch.nn.Module:
        return self.showo

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.showo.model.embed_input_ids(input_ids)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_input_ids(input_ids)

    def prepare_runner_inputs(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        req_ids: Sequence[str],
        num_computed_tokens: Sequence[int],
        num_scheduled_tokens: Sequence[int],
        input_ids_buffer: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        del num_computed_tokens, input_ids_buffer
        self._runner_layout = [(str(rid), int(n)) for rid, n in zip(req_ids, num_scheduled_tokens, strict=False)]
        return input_ids, positions

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        hidden = self.showo.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )
        if isinstance(hidden, torch.Tensor) and self._runner_layout:
            offset = 0
            for rid, count in self._runner_layout:
                if count > 0:
                    self._prefix_hidden[rid] = hidden[offset : offset + count].detach().contiguous()
                offset += count
        return hidden

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.showo.compute_logits(hidden_states)

    def get_kv_transfer_metadata(self, req_id: str, *, num_computed_tokens: int | None = None) -> dict[str, Any]:
        hidden = self._prefix_hidden.pop(req_id, None)
        result: dict[str, Any] = {"prefix_len": int(num_computed_tokens or (hidden.shape[0] if hidden is not None else 0))}
        if hidden is not None:
            result["aux_tensors"] = {"prefix_hidden_states": hidden}
        return result

    def flush_pending_metadata(self, req_ids: Sequence[str]) -> None:
        del req_ids

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=[
                "image_embedder_und.", "image_embedder_gen.", "und_trans.",
                "position_embedding.", "fusion_proj.", "time_embed.",
                "time_embed_proj.", "diff_proj.", "diffusion_head_a.",
                "diffusion_head_b.",
            ],
        )
        return loader.load_weights(weights)


__all__ = ["OmniShowO2ForConditionalGeneration"]
