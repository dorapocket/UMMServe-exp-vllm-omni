# SPDX-License-Identifier: Apache-2.0
"""JanusFlow-specific extra parameter contracts.

Keys listed here are forwarded from ``extra_body`` (online) / ``extra_args``
(offline) into ``OmniDiffusionSamplingParams.extra_args`` for the
``JanusFlowPipeline``; unknown keys are dropped.
"""

JANUS_FLOW_EXTRA_BODY_PARAMS = frozenset(
    {
        "cfg_weight",
        "guidance_scale",
        "batch_size",
        "max_tokens",
        "do_sample",
        "temperature",
        "top_p",
        "ignore_eos",
    }
)

JANUS_FLOW_EXTRA_OUTPUT_PARAMS = frozenset({"text_output"})
