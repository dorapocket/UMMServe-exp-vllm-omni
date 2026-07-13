"""CPU-only regression tests for the E1 BAGEL understanding contract."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from vllm_omni.distributed.omni_connectors.utils.serialization import (
    OmniMsgpackDecoder,
    OmniMsgpackEncoder,
)
from vllm_omni.diffusion.models.bagel.pipeline_bagel import (
    SiglipNaViTWrapper,
    _restore_siglip_patch_conv_weight,
)
from vllm_omni.entrypoints.openai.serving_chat import (
    OmniOpenAIServingChat,
    _is_single_stage_bagel_eval_serving,
)
from vllm_omni.model_extras.bagel import (
    BAGEL_EXTRA_BODY_PARAMS,
    BAGEL_VLM_THINK_SYSTEM_PROMPT,
    build_bagel_eval_engine_prompt,
    build_bagel_vlm_understanding_prompt,
)
from vllm_omni.outputs import OmniRequestOutput


class BagelEvalUnderstandingTest(unittest.TestCase):
    def test_flat_siglip_patch_weight_restores_official_column_order(self) -> None:
        conv = torch.arange(2 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2)
        official_flat = conv.permute(0, 2, 3, 1).reshape(2, -1)
        restored = _restore_siglip_patch_conv_weight(
            official_flat, tuple(conv.shape)
        )
        torch.testing.assert_close(restored, conv)
        self.assertFalse(torch.equal(official_flat.view_as(conv), conv))

    def test_siglip_wrapper_applies_checkpoint_post_layernorm(self) -> None:
        class Encoder(nn.Module):
            def forward(self, *, inputs_embeds, attention_mask):
                del attention_mask
                return SimpleNamespace(last_hidden_state=inputs_embeds)

        class AddOne(nn.Module):
            def forward(self, value):
                return value + 1

        class Embeddings(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embedding = nn.Conv2d(1, 1, 1, bias=False)
                self.patch_embedding.weight.data.fill_(1)
                self.position_embedding = nn.Embedding(1, 1)
                self.position_embedding.weight.data.zero_()

        class Vision(nn.Module):
            def __init__(self):
                super().__init__()
                self.embeddings = Embeddings()
                self.encoder = Encoder()
                self.post_layernorm = AddOne()

        wrapper = SiglipNaViTWrapper(Vision())
        output = wrapper(
            packed_pixel_values=torch.zeros((1, 1)),
            packed_flattened_position_ids=torch.zeros(1, dtype=torch.long),
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
            max_seqlen=1,
        )
        torch.testing.assert_close(output, torch.ones((1, 1)))

    def test_understanding_prompt_matches_official_interleave_order(self) -> None:
        prompt = build_bagel_vlm_understanding_prompt(
            "Does the fruit look ripe?", with_image=True
        )
        self.assertEqual(prompt, (
            f"<|im_start|>{BAGEL_VLM_THINK_SYSTEM_PROMPT}<|im_end|>"
            "<|vision_start|><|image_pad|><|vision_end|>"
            "<|im_start|>Does the fruit look ripe?<|im_end|>"
            "<|im_start|>"
        ))
        self.assertNotIn("generate the image", prompt)
        self.assertIn("provide the user with the answer", prompt)

    def test_eval_switch_is_explicitly_declared(self) -> None:
        self.assertIn("eval_understanding", BAGEL_EXTRA_BODY_PARAMS)

    def test_topology_specific_engine_prompt_avoids_double_wrapping(self) -> None:
        question = "Does the fruit look ripe?"
        replica_prompt = build_bagel_eval_engine_prompt(
            question, with_image=True, single_stage_diffusion=True
        )
        split_prompt = build_bagel_eval_engine_prompt(
            question, with_image=True, single_stage_diffusion=False
        )
        self.assertEqual(replica_prompt, question)
        self.assertEqual(
            split_prompt,
            build_bagel_vlm_understanding_prompt(question, with_image=True),
        )
        self.assertEqual(split_prompt.count(BAGEL_VLM_THINK_SYSTEM_PROMPT), 1)

    def test_single_stage_detection_covers_unified_omni_server(self) -> None:
        diffusion_only = type("Serving", (), {
            "_diffusion_mode": True,
            "engine_client": None,
        })()
        unified_single = type("Serving", (), {
            "_diffusion_mode": False,
            "engine_client": type("Engine", (), {
                "stage_configs": [type("Stage", (), {"stage_type": "diffusion"})()],
            })(),
        })()
        multi_stage = type("Serving", (), {
            "_diffusion_mode": False,
            "engine_client": type("Engine", (), {
                "stage_configs": [
                    type("Stage", (), {"stage_type": "llm"})(),
                    type("Stage", (), {"stage_type": "diffusion"})(),
                ],
            })(),
        })()
        self.assertTrue(_is_single_stage_bagel_eval_serving(diffusion_only))
        self.assertTrue(_is_single_stage_bagel_eval_serving(unified_single))
        self.assertFalse(_is_single_stage_bagel_eval_serving(multi_stage))

    def test_multistage_image_ready_stamp_survives_empty_registry_resolution(self) -> None:
        serving = object.__new__(OmniOpenAIServingChat)
        serving._diffusion_extra_output_params = frozenset()
        stamp = 123_456_789
        self.assertEqual(serving._get_diffusion_extra_output_params(
            {"eval_image_ready_monotonic_ns": stamp}
        ), {"eval_image_ready_monotonic_ns": stamp})

    def test_multistage_gpu_service_telemetry_survives_empty_registry_resolution(self) -> None:
        serving = object.__new__(OmniOpenAIServingChat)
        serving._diffusion_extra_output_params = frozenset()
        telemetry = {
            "eval_gpu_service_cuda_ms_by_rank": [
                {"rank": 0, "elapsed_ms": 11.0}
            ],
            "eval_gpu_service_rank_count": 1,
            "eval_gpu_service_gpu_ms": 11.0,
            "eval_gpu_service_source": "torch_cuda_event_pipeline_forward",
            "eval_gpu_service_scope": "diffusion_stage",
            "eval_gpu_service_complete": False,
            "eval_gpu_service_request_count": 1,
        }
        self.assertEqual(
            serving._get_diffusion_extra_output_params(telemetry),
            telemetry,
        )

    def test_image_ready_stamp_survives_stage_process_transport(self) -> None:
        stamp = 123_456_789
        output = OmniRequestOutput.from_diffusion(
            request_id="r",
            images=[],
            prompt="p",
            custom_output={"eval_image_ready_monotonic_ns": stamp},
        )
        wire = OmniMsgpackEncoder().encode({"type": "result", "output": output})
        decoded = OmniMsgpackDecoder().decode(wire)["output"]
        self.assertEqual(
            decoded.custom_output["eval_image_ready_monotonic_ns"], stamp
        )


if __name__ == "__main__":
    unittest.main()
