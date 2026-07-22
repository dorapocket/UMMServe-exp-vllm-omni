from __future__ import annotations

import copy

from transformers import AutoConfig, PretrainedConfig, Qwen2Config


class CustomShowO2Config(PretrainedConfig):
    model_type = "custom_show_o2"
    is_composition = True
    is_mm_prefix_lm = True

    def __init__(self, llm_config=None, **kwargs):
        super().__init__(**kwargs)
        raw = llm_config or {"architectures": ["Qwen2ForCausalLM"]}
        self.llm_config = raw if isinstance(raw, Qwen2Config) else Qwen2Config(**raw)
        for name, default in {
            "image_latent_dim": 16, "patch_size": 2, "clip_latent_dim": 1152,
            "hidden_size": 1536, "num_diffusion_layers": 10, "add_time_embeds": True,
            "add_qk_norm": True, "siglip_num_hidden_layers": 26,
            "siglip_num_attention_heads": 16, "siglip_intermediate_size": 4304,
            "siglip_num_positions": 729, "vae_type": "wan21",
            "vae_pretrained_model_path": "Wan2.1_VAE.pth", "boi_id": 151652,
            "eoi_id": 151653, "img_pad_id": 151655, "bos_id": 151644,
            "eos_id": 151645,
        }.items():
            setattr(self, name, kwargs.get(name, default))
        self.tie_word_embeddings = self.llm_config.tie_word_embeddings

    @property
    def text_config(self):
        return self.llm_config

    def to_dict(self):
        output = copy.deepcopy(self.__dict__)
        output["llm_config"] = self.llm_config.to_dict()
        output["model_type"] = self.model_type
        return output


AutoConfig.register("custom_show_o2", CustomShowO2Config)
__all__ = ["CustomShowO2Config"]
