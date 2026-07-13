"""CPU-only regression tests for the E1 BAGEL understanding contract."""

import unittest

from vllm_omni.distributed.omni_connectors.utils.serialization import (
    OmniMsgpackDecoder,
    OmniMsgpackEncoder,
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
