"""Hugging Face config shim for the staged SenseNova-U1 compatibility path.

The released checkpoint declares ``model_type=neo_chat`` but does not ship
its remote-code Python files in the frozen local snapshot.  Reuse the exact
config parser from the already validated vLLM SenseNova port while retaining
the checkpoint's public model type.  This module changes no model math.
"""

from transformers import AutoConfig

from vllm_mot_plugin.models.sensenova_u1.config import (
    CustomSenseNovaU1Config,
)


class SenseNovaU1Config(CustomSenseNovaU1Config):
    model_type = "neo_chat"

    # Transformers synthesizes a minimal PreTrainedConfig signature for an
    # otherwise empty subclass; explicitly forward the composite fields so
    # llm_config/vision_config are materialized as config objects.
    def __init__(
        self,
        vision_config=None,
        llm_config=None,
        use_backbone_lora=0,
        use_llm_lora=0,
        downsample_ratio=0.5,
        template=None,
        img_start_token_id=151670,
        img_context_token_id=151669,
        img_end_token_id=151671,
        **kwargs,
    ):
        super().__init__(
            vision_config=vision_config,
            llm_config=llm_config,
            use_backbone_lora=use_backbone_lora,
            use_llm_lora=use_llm_lora,
            downsample_ratio=downsample_ratio,
            template=template,
            img_start_token_id=img_start_token_id,
            img_context_token_id=img_context_token_id,
            img_end_token_id=img_end_token_id,
            **kwargs,
        )


AutoConfig.register("neo_chat", SenseNovaU1Config, exist_ok=True)

__all__ = ["SenseNovaU1Config"]
