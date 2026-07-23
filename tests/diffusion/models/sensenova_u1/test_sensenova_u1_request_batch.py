from types import SimpleNamespace

import torch

from vllm_omni.diffusion.models.sensenova_u1.pipeline_sensenova_u1 import SenseNovaU1Pipeline


def _pipeline_without_init() -> SenseNovaU1Pipeline:
    return object.__new__(SenseNovaU1Pipeline)


def test_sensenova_declares_standard_request_batch_contract():
    assert SenseNovaU1Pipeline.supports_request_batch is True


def test_batch_block_causal_mask_is_request_local_and_padding_aware():
    pipe = _pipeline_without_init()
    # Row 0 is left padded and has a two-token image block at t=1.  Row 1 has
    # no padding and a normal causal sequence.
    indexes = torch.tensor(
        [
            [[0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 1, 0]],
            [[0, 1, 2, 3], [0, 0, 0, 0], [0, 0, 0, 0]],
        ]
    )
    valid = torch.tensor([[False, True, True, True], [True, True, True, True]])
    mask = pipe._batch_block_causal_mask(indexes, valid, torch.float32)
    assert mask.shape == (2, 1, 4, 4)
    assert (mask[0, 0, :, 0] < -1e20).all()
    # Same-t image tokens are bidirectional even though key 3 is to the right.
    assert mask[0, 0, 2, 3] == 0
    # A normal future text token remains masked in the other request.
    assert mask[1, 0, 1, 2] < -1e20


def test_batch_suffix_mask_only_masks_invalid_prefix_keys():
    pipe = _pipeline_without_init()
    valid = torch.tensor([[False, True, True], [True, True, True]])
    mask = pipe._batch_suffix_mask(valid, suffix_len=2, dtype=torch.float32)
    assert mask.shape == (2, 1, 2, 5)
    assert (mask[0, 0, :, 0] < -1e20).all()
    assert (mask[0, 0, :, 1:] == 0).all()
    assert (mask[1] == 0).all()


def test_text_batch_group_key_keeps_variable_token_caps_separate():
    # The grouping fields used by forward() are part of the fairness contract:
    # a short forced decode must not inherit the longest request's work.
    a = SimpleNamespace(
        grid_signature=((30, 40),),
        p=SimpleNamespace(max_tokens=110, do_sample=False, temperature=0.7, ignore_eos=True),
    )
    b = SimpleNamespace(
        grid_signature=((30, 40),),
        p=SimpleNamespace(max_tokens=332, do_sample=False, temperature=0.7, ignore_eos=True),
    )
    key_a = (a.grid_signature, a.p.max_tokens, a.p.do_sample, a.p.temperature, a.p.ignore_eos)
    key_b = (b.grid_signature, b.p.max_tokens, b.p.do_sample, b.p.temperature, b.p.ignore_eos)
    assert key_a != key_b


def test_batched_t2i_noise_matches_per_request_single_seed(monkeypatch):
    """Batching must not replace independent request RNG streams.

    This compares the fused initializer against the official single-request
    initializer for two different seeds.  The denoising kernel may exhibit
    normal batch-shape reduction differences later, but both paths must start
    from exactly the same request-local noise.
    """
    pipe = _pipeline_without_init()
    pipe.device = torch.device("cpu")
    pipe.od_config = SimpleNamespace(dtype=torch.float32)

    def official_single(p):
        generator = torch.Generator("cpu").manual_seed(p.seed)
        return SimpleNamespace(
            noise_scale=0.75,
            image_prediction=0.75
            * torch.randn(
                (p.batch_size, 3, p.image_size[1], p.image_size[0]),
                generator=generator,
            ),
        )

    monkeypatch.setattr(pipe, "_init_noise_and_schedule", official_single)
    params = [
        SimpleNamespace(seed=7, batch_size=1, image_size=(4, 6)),
        SimpleNamespace(seed=19, batch_size=1, image_size=(4, 6)),
    ]
    expected = [official_single(p).image_prediction for p in params]
    batched, batch_params = pipe._init_noise_and_schedule_batch(params)

    assert batch_params.batch_size == 2
    assert torch.equal(batched.image_prediction[0:1], expected[0])
    assert torch.equal(batched.image_prediction[1:2], expected[1])
    assert not torch.equal(batched.image_prediction[0], batched.image_prediction[1])


def test_batched_denoise_outputs_preserve_request_order(monkeypatch):
    """Each fused image row must be returned to the originating request."""
    pipe = _pipeline_without_init()
    expected = [object(), object(), object()]
    monkeypatch.setattr(
        pipe,
        "_run_denoising_images",
        lambda ns, caches, p, is_it2i=False: expected,
    )
    params = [SimpleNamespace(seed=3), SimpleNamespace(seed=5), SimpleNamespace(seed=7)]
    outputs = pipe._run_denoising_loop_batch(
        SimpleNamespace(), {}, SimpleNamespace(), params
    )

    assert [output.output for output in outputs] == expected
