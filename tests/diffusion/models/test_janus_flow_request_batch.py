from types import SimpleNamespace

import torch

from vllm_omni.diffusion.models.janus_flow.pipeline_janus_flow import JanusFlowPipeline


def test_t2i_batch_mask_preserves_left_padded_relative_positions() -> None:
    pipeline = SimpleNamespace(device=torch.device("cpu"), top_cfg=SimpleNamespace(n_lat=3))
    valid = torch.tensor([[False, True, True], [True, True, True]])

    cond = JanusFlowPipeline._build_t2i_batch_mask(
        pipeline, valid, [1, 0], uncond=False
    )
    uncond = JanusFlowPipeline._build_t2i_batch_mask(
        pipeline, valid, [1, 0], uncond=True
    )

    assert cond.shape == (2, 1, 6, 6)
    assert torch.isfinite(cond[0, 0, 0, 0])  # safe left-pad query
    assert torch.isneginf(cond[0, 0, 3, 0])  # real query cannot see pad key
    assert torch.isfinite(cond[0, 0, 3, 1])
    assert torch.isfinite(cond[0, 0, 3, 2])
    assert torch.isfinite(uncond[0, 0, 3, 1])  # BOS remains visible
    assert torch.isneginf(uncond[0, 0, 3, 2])  # conditional text is masked
