# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Show-o2 rectified-flow Euler schedule + omni attention mask (byte-parity).

Timestep table (reference ``transport/integrators.py:99-101``):

    t = linspace(0, 1, num_inference_steps)
    t = t / (t + shift - shift * t)          # shift = time_shifting_factor (3.0)

At inference ``do_shift`` is NOT passed to ``sample_ode`` so the extra
lin-function ``time_shift`` never fires. The Euler integrator (torchdiffeq
``odeint(method="euler")``) then does ``N-1`` steps over the ``N`` points, each
``x_{i+1} = x_i + v(x_i, t_i) * (t_{i+1} - t_i)`` with the state in fp32
(``integrators.py:106-121``). Note the sign is ``+v*dt`` (t ascends 0->1).
"""

from __future__ import annotations

import torch


def build_timesteps(
    num_inference_steps: int,
    time_shifting_factor: float = 3.0,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    """Return the ``num_inference_steps`` shifted time points (ascending 0->~1)."""
    t = torch.linspace(0.0, 1.0, num_inference_steps, device=device, dtype=dtype)
    if time_shifting_factor:
        s = time_shifting_factor
        t = t / (t + s - s * t)
    return t


def build_omni_attn_mask(B: int, LEN: int, modality_positions, device, dtype=torch.float32) -> torch.Tensor:
    """Additive omni mask ``(B, 1, LEN, LEN)``: causal (text) + each image span
    internally bidirectional; 0 where allowed, large-negative where masked.

    Byte-identical to reference ``omni_attn_mask_naive(..., inverted=True)``
    (models/omni_attention.py:56-70) except the fill value is a finite dtype-min
    rather than ``iinfo(long).min`` cast.
    """
    attn = torch.tril(torch.ones((B, 1, LEN, LEN), dtype=torch.long, device=device))
    for b in range(B):
        for offset, length in modality_positions[b]:
            o, ln = int(offset), int(length)
            if ln > 0:
                attn[b, :, o : o + ln, o : o + ln] = 1
    inv = 1 - attn
    neg = torch.finfo(dtype).min
    return inv.to(dtype).masked_fill(inv.to(torch.bool), neg)


__all__ = ["build_timesteps", "build_omni_attn_mask"]
