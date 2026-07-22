"""AR stage for the native vLLM-Omni JanusFlow split pipeline."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import torch
from transformers import LlamaConfig
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.llama import LlamaForCausalLM
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.sequence import IntermediateTensors


class OmniJanusFlowForConditionalGeneration(torch.nn.Module, SupportsPP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        top = vllm_config.model_config.hf_config
        raw = getattr(top, "language_config")
        llm_config = raw if isinstance(raw, LlamaConfig) else LlamaConfig(**(raw.to_dict() if hasattr(raw, "to_dict") else raw))
        llm_vllm_config = vllm_config.with_hf_config(llm_config, architectures=["LlamaForCausalLM"])
        self.language_model = LlamaForCausalLM(vllm_config=llm_vllm_config, prefix="language_model")
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
        self._runner_layout: list[tuple[str, int]] = []
        self._prefix_hidden: dict[str, torch.Tensor] = {}

    def get_language_model(self) -> torch.nn.Module:
        return self.language_model

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.model.embed_input_ids(input_ids)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_input_ids(input_ids)

    def prepare_runner_inputs(self, input_ids, positions, inputs_embeds, req_ids: Sequence[str],
                              num_computed_tokens, num_scheduled_tokens: Sequence[int], input_ids_buffer=None):
        del num_computed_tokens, input_ids_buffer
        self._runner_layout = [(str(rid), int(n)) for rid, n in zip(req_ids, num_scheduled_tokens, strict=False)]
        return input_ids, positions

    def forward(self, input_ids, positions, intermediate_tensors: IntermediateTensors | None = None,
                inputs_embeds=None, **kwargs):
        if intermediate_tensors is not None:
            inputs_embeds = None
        hidden = self.language_model.model(input_ids=input_ids, positions=positions,
                                           intermediate_tensors=intermediate_tensors,
                                           inputs_embeds=inputs_embeds)
        if isinstance(hidden, torch.Tensor) and self._runner_layout:
            offset = 0
            for rid, count in self._runner_layout:
                if count > 0:
                    self._prefix_hidden[rid] = hidden[offset : offset + count].detach().contiguous()
                offset += count
        return hidden

    def compute_logits(self, hidden_states: torch.Tensor):
        return self.language_model.compute_logits(hidden_states)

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
                "vision_gen_enc_model.", "vision_gen_enc_aligner.",
                "vision_gen_dec_model.", "vision_gen_dec_aligner.",
                "vision_gen_dec_aligner_norm.", "vision_und_enc_model.",
                "vision_und_enc_aligner.", "beg_of_und_embed",
            ],
        )
        return loader.load_weights(weights)


__all__ = ["OmniJanusFlowForConditionalGeneration"]
