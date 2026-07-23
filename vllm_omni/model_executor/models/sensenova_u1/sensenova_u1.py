"""Paged-AR stage for the staged vLLM-Omni SenseNova-U1 baseline.

This is deliberately an AR-only compatibility wrapper.  It uses the same
native vLLM MoT backbone, multimodal processor, 3-D RoPE, and paged KV path as
the validated SenseNova vLLM port, but does not instantiate the downstream FM
modules.  The latter remain owned by vLLM-Omni's diffusion stage.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_mot_plugin.models.sensenova_u1.model import (
    CustomSenseNovaU1ForConditionalGeneration,
)
from vllm_mot_plugin.models.sensenova_u1.preprocessor import (
    CustomSenseNovaU1DummyInputsBuilder,
    CustomSenseNovaU1MultiModalProcessor,
    CustomSenseNovaU1ProcessingInfo,
)
from vllm_mot_plugin.models.sensenova_u1.image_gen.constants import (
    IMG_START_TOKEN,
    SYSTEM_MESSAGE_FOR_GEN,
)
from vllm_mot_plugin.models.sensenova_u1.image_gen.prompt import build_t2i_query
from vllm_mot_plugin.models.sensenova_u1.qwen3_mot import (
    SenseNovaQwen3MoTForCausalLM,
)
from vllm_mot_plugin.models.sensenova_u1.vision_neo import NEOVisionModel


class OmniSenseNovaU1MultiModalProcessor(CustomSenseNovaU1MultiModalProcessor):
    """Apply the reference T2I scaffold before native vLLM token batching."""

    def _call_hf_processor(
        self,
        prompt,
        mm_data,
        mm_kwargs,
        tok_kwargs,
    ):
        modalities = mm_kwargs.get("modalities") or []
        cfg_uncond = bool(mm_kwargs.get("sensenova_cfg_uncond", False))
        has_input_image = bool(mm_data.get("images") or mm_data.get("image"))
        if "image" in modalities and not has_input_image:
            # Both the conditional parent and the empty CFG companion pass
            # through this exact reference constructor.
            prompt = "" if cfg_uncond else str(prompt)
            system = SYSTEM_MESSAGE_FOR_GEN if prompt else ""
            prompt = build_t2i_query(
                str(prompt),
                system_message=system,
                append_text=(
                    "<think>\n\n</think>\n\n" + IMG_START_TOKEN
                    if prompt
                    else IMG_START_TOKEN
                ),
            )
        # OpenAI's multistage serving layer supplies output sizing and
        # modality routing through mm_processor_kwargs.  They are not HF
        # processor constructor parameters for SenseNova; image dimensions
        # stay on the downstream DiffusionSamplingParams.
        safe_mm_kwargs = {
            key: value
            for key, value in mm_kwargs.items()
            if key not in {
                "modalities",
                "target_h",
                "target_w",
                "sensenova_cfg_uncond",
            }
        }
        return super()._call_hf_processor(
            prompt,
            mm_data,
            safe_mm_kwargs,
            tok_kwargs,
        )


@MULTIMODAL_REGISTRY.register_processor(
    OmniSenseNovaU1MultiModalProcessor,
    info=CustomSenseNovaU1ProcessingInfo,
    dummy_inputs=CustomSenseNovaU1DummyInputsBuilder,
)
class OmniSenseNovaU1ForConditionalGeneration(
    CustomSenseNovaU1ForConditionalGeneration
):
    """SenseNova understanding/prefix stage with vLLM continuous batching."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Do not call the parent constructor: it also owns the flow-matching
        # modules.  Static split places those only in the diffusion process.
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.config = config

        llm_vllm_config = vllm_config.with_hf_config(
            config.llm_config, architectures=["Qwen3ForCausalLM"]
        )
        self.language_model = SenseNovaQwen3MoTForCausalLM(
            vllm_config=llm_vllm_config,
            prefix=maybe_prefix(prefix, "language_model"),
        )
        self.vision_model = NEOVisionModel(config.vision_config)
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_kv_transfer_metadata(
        self,
        req_id: str,
        *,
        num_computed_tokens: int | None = None,
    ) -> dict[str, Any]:
        del req_id
        return {"prefix_len": int(num_computed_tokens or 0)}

    def flush_pending_metadata(self, req_ids) -> None:
        del req_ids

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        loader = AutoWeightsLoader(self, skip_prefixes=["fm_modules."])
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


__all__ = [
    "OmniSenseNovaU1ForConditionalGeneration",
    "OmniSenseNovaU1MultiModalProcessor",
]
