from __future__ import annotations

import copy

from transformers import AutoConfig, LlamaConfig, PretrainedConfig


class JanusFlowConfig(PretrainedConfig):
    model_type = "janus_flow"
    is_composition = True
    is_mm_prefix_lm = False

    def __init__(self, language_config=None, vision_gen_enc_config=None,
                 vision_gen_dec_config=None, vision_und_enc_config=None, **kwargs):
        super().__init__(**kwargs)
        raw = language_config or {"architectures": ["LlamaForCausalLM"]}
        self.language_config = raw if isinstance(raw, LlamaConfig) else LlamaConfig(**raw)
        self.vision_gen_enc_config = vision_gen_enc_config or {}
        self.vision_gen_dec_config = vision_gen_dec_config or {}
        self.vision_und_enc_config = vision_und_enc_config or {}
        for name, default in {
            "sdxl_vae_id": "stabilityai/sdxl-vae", "sdxl_scaling_factor": 0.13025,
            "num_image_tokens": 576, "n_lat": 577, "latent_dim": 4,
            "latent_hw": 48, "img_size": 384, "bos_id": 100000,
            "eos_id": 100001, "pad_id": 100002, "image_id": 100003,
            "image_beg_id": 100005, "image_end_id": 100006,
        }.items():
            setattr(self, name, kwargs.get(name, default))
        self.tie_word_embeddings = self.language_config.tie_word_embeddings

    @property
    def text_config(self):
        return self.language_config

    def to_dict(self):
        output = copy.deepcopy(self.__dict__)
        output["language_config"] = self.language_config.to_dict()
        output["model_type"] = self.model_type
        return output


AutoConfig.register("janus_flow", JanusFlowConfig)
__all__ = ["JanusFlowConfig"]
