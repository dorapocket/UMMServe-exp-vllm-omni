# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

SENSENOVA_U1_EXTRA_BODY_PARAMS = frozenset(
    {
        "think",
        "cfg_scale",
        "cfg_norm",
        "timestep_shift",
        "t_eps",
        "img_cfg_scale",
        "max_tokens",
        # Evaluation-only compatibility controls.  E1 independent AR is an
        # image-conditioned understanding question whose assistant prefix ends
        # in an open ``<think>`` block and naturally stops at ``</think>``/EOS.
        # Single-stage Omni otherwise runs a complete assistant turn, which is
        # a different semantic task.
        "eval_think_only",
        "ignore_eos",
    }
)
SENSENOVA_U1_EXTRA_OUTPUT_PARAMS = frozenset(
    {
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
