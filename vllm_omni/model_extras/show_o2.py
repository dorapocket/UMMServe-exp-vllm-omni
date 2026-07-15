# SPDX-License-Identifier: Apache-2.0
"""Show-o2-specific extra parameter contracts.

Keys listed here are forwarded from ``extra_body`` (online) / ``extra_args``
(offline) into ``OmniDiffusionSamplingParams.extra_args`` for the
``ShowO2Pipeline``; unknown keys are dropped.
"""

SHOW_O2_EXTRA_BODY_PARAMS = frozenset(
    {
        "guidance_scale",
        "time_shifting_factor",
        "max_new_tokens",
        "max_tokens",
        "temperature",
        "top_k",
        "ignore_eos",
    }
)

SHOW_O2_EXTRA_OUTPUT_PARAMS = frozenset({"text_output"})
