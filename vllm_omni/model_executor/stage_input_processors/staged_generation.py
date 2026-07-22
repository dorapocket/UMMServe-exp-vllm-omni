"""CFG companion and transferred-prefix helpers for compatibility pipelines."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

from vllm_omni.model_executor.stage_input_processors.bagel import ExpandedPrompt

logger = logging.getLogger(__name__)

CFG_TEXT_SUFFIX = "__cfg_text"


def _is_image_request(prompt: Any) -> bool:
    return isinstance(prompt, dict) and "image" in (prompt.get("modalities") or [])


def expand_show_o2_cfg(prompt: Any, sampling_params: Any) -> list[ExpandedPrompt]:
    del sampling_params
    if not _is_image_request(prompt):
        return []
    # Exact empty-text Show-o2 prefix: [BOS=<|im_start|>, BOI=<|vision_start|>].
    return [ExpandedPrompt(prompt="<|im_start|><|vision_start|>", role="cfg_text", request_id_suffix=CFG_TEXT_SUFFIX)]


def expand_janus_flow_cfg(prompt: Any, sampling_params: Any) -> list[ExpandedPrompt]:
    del sampling_params
    if not _is_image_request(prompt):
        return []
    # JanusFlow tokenizer prepends BOS to the empty string, matching the
    # reference BOS-only unconditional branch.
    return [ExpandedPrompt(prompt="", role="cfg_text", request_id_suffix=CFG_TEXT_SUFFIX)]


def collect_cfg_prefixes(request_id: str, cfg_request_ids: dict[str, str],
                         kv_transfer_manager: Any, target_device: Any | None = None) -> dict[str, Any]:
    del request_id
    result: dict[str, Any] = {}
    for role, companion_rid in cfg_request_ids.items():
        data, size = kv_transfer_manager.receive_kv_cache_for_request(companion_rid, target_device)
        if not data or "layer_blocks" not in data:
            logger.warning("Missing CFG prefix for role=%s rid=%s", role, companion_rid)
            continue
        result[f"{role}_past_key_values"] = SimpleNamespace(**data["layer_blocks"])
        result[f"{role}_kv_metadata"] = data.get("metadata") or {}
        result[f"{role}_kv_aux_tensors"] = data.get("aux_tensors") or {}
        logger.info("Collected CFG prefix role=%s rid=%s bytes=%d", role, companion_rid, size)
    return result


__all__ = ["expand_show_o2_cfg", "expand_janus_flow_cfg", "collect_cfg_prefixes"]
