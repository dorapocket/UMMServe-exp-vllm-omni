# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import Any

from PIL import Image


# Byte-for-byte copy of the image-understanding thinking instruction in the
# official BAGEL ``InterleaveInferencer``.  Keep this separate from the image
# generation planning prompt: the latter asks the model to plan an answer
# *image* and is not a valid VQA/understanding workload.
BAGEL_VLM_THINK_SYSTEM_PROMPT = (
    "You should first think about the reasoning process in the mind and then "
    "provide the user with the answer. \n"
    "The reasoning process is enclosed within <think> </think> tags, "
    "i.e. <think> reasoning process here </think> answer here"
)


def build_bagel_vlm_understanding_prompt(
    question: str,
    *,
    with_image: bool,
) -> str:
    """Return the official BAGEL understanding token-layout as text.

    The reference inferencer appends three contexts in order: wrapped VLM
    system instruction, ViT-only image, wrapped user question, then a start
    token for AR generation.  Keeping the construction here lets the split
    VLM path and the single-stage compatibility path share one auditable
    contract without changing either scheduler.
    """
    parts = [
        f"<|im_start|>{BAGEL_VLM_THINK_SYSTEM_PROMPT}<|im_end|>",
    ]
    if with_image:
        parts.append("<|vision_start|><|image_pad|><|vision_end|>")
    parts.extend((f"<|im_start|>{question}<|im_end|>", "<|im_start|>"))
    return "".join(parts)


def build_bagel_eval_engine_prompt(
    question: str,
    *,
    with_image: bool,
    single_stage_diffusion: bool,
) -> str:
    """Build the topology-specific engine input for eval understanding.

    Multi-stage BAGEL sends the prompt to the AR engine, so it needs the
    complete official interleave layout here.  The single-stage diffusion
    pipeline constructs that same layout internally around its manually
    prefetched ViT context; passing the wrapped layout to it would duplicate
    the system/image/question segments.
    """
    if single_stage_diffusion:
        return question
    return build_bagel_vlm_understanding_prompt(question, with_image=with_image)


def build_text_to_image_prompt(
    prompt: str,
    negative_prompt: str | None,
    height: int | None = None,
    width: int | None = None,
) -> dict[str, Any]:
    text_prompt: dict[str, Any] = {
        "prompt": f"<|im_start|>{prompt}<|im_end|>",
        "modalities": ["image"],
        "mm_processor_kwargs": {
            "target_h": height,
            "target_w": width,
            "modalities": ["image"],
        },
    }
    if negative_prompt is not None:
        text_prompt["negative_prompt"] = negative_prompt
    return text_prompt


def build_image_to_image_prompt(
    prompt: str,
    negative_prompt: str | None,
    input_image: Image.Image | list[Image.Image],
    height: int | None = None,
    width: int | None = None,
) -> dict[str, Any]:
    img_prompt: dict[str, Any] = {
        "prompt": f"<|fim_middle|><|im_start|>{prompt}<|im_end|>",
        "modalities": ["img2img"],
        "multi_modal_data": {"img2img": input_image},
        "mm_processor_kwargs": {"modalities": ["img2img"]},
    }
    if height is not None:
        img_prompt["mm_processor_kwargs"]["target_h"] = height
    if width is not None:
        img_prompt["mm_processor_kwargs"]["target_w"] = width
    if negative_prompt is not None:
        img_prompt["negative_prompt"] = negative_prompt
    return img_prompt


BAGEL_EXTRA_BODY_PARAMS = frozenset(
    {
        "cfg_text_scale",
        "cfg_img_scale",
        "cfg_interval",
        "cfg_renorm_type",
        "cfg_renorm_min",
        "negative_prompt",
        "think",
        "max_think_tokens",
        "ignore_eos",
        "do_sample",
        "text_temperature",
        "timestep_shift",
        # Evaluation-only compatibility switch.  It selects BAGEL's existing
        # VLM image-understanding path; it does not alter scheduling/execution
        # policy.  Kept explicit so unknown request fields cannot silently
        # change model behavior.
        "eval_understanding",
    }
)
BAGEL_EXTRA_OUTPUT_PARAMS = frozenset(
    {
        "text_output",
        "think_text",
        "eval_token_monotonic_ns",
        "eval_image_ready_monotonic_ns",
        "eval_gpu_service_cuda_ms_by_rank",
        "eval_gpu_service_rank_count",
        "eval_gpu_service_gpu_ms",
        "eval_gpu_service_source",
        "eval_gpu_service_scope",
        "eval_gpu_service_complete",
        "eval_gpu_service_request_count",
    }
)
BAGEL_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES = True
