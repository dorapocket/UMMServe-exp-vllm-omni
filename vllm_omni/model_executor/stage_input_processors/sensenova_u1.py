"""CFG companion helpers for the staged SenseNova-U1 baseline."""

from __future__ import annotations

from typing import Any

from vllm_omni.model_executor.stage_input_processors.bagel import ExpandedPrompt
from vllm_omni.model_executor.stage_input_processors.staged_generation import (
    collect_cfg_prefixes,
)
from vllm_mot_plugin.models.sensenova_u1.image_gen.constants import IMG_START_TOKEN
from vllm_mot_plugin.models.sensenova_u1.image_gen.prompt import build_t2i_query


def _is_image_request(prompt: Any) -> bool:
    return isinstance(prompt, dict) and "image" in (prompt.get("modalities") or [])


def expand_sensenova_cfg(
    prompt: Any, sampling_params: Any
) -> list[ExpandedPrompt]:
    del sampling_params
    if not _is_image_request(prompt):
        return []
    return [
        ExpandedPrompt(
            prompt={
                # Construct before InputProcessor: it rejects an empty raw
                # decoder prompt and prompt post-processing is too late.
                "prompt": build_t2i_query(
                    "", system_message="", append_text=IMG_START_TOKEN
                ),
                "modalities": ["image"],
                "mm_processor_kwargs": {"modalities": ["image"]},
            },
            role="cfg_text",
            request_id_suffix="__cfg_text",
        )
    ]


def collect_sensenova_cfg(
    request_id: str,
    cfg_request_ids: dict[str, str],
    kv_transfer_manager: Any,
    target_device: Any | None = None,
) -> dict[str, Any]:
    return collect_cfg_prefixes(
        request_id,
        cfg_request_ids,
        kv_transfer_manager,
        target_device,
    )


__all__ = ["expand_sensenova_cfg", "collect_sensenova_cfg"]
