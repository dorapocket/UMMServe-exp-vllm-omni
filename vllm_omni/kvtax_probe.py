# SPDX-License-Identifier: Apache-2.0
"""KV-tax measurement probes (vllm-mot motivation experiment).

Zero-overhead unless the KVTAX_OUT env var points at a directory; then each
probe appends one JSON line per event to kvtax_<pid>.jsonl in that directory.
GPU segments are timed with CUDA events on the current stream (wall time is
recorded alongside for cross-checking). Events carry epoch timestamps so the
sender/receiver processes can be stitched into one timeline offline.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import torch

_OUT_DIR = os.environ.get("KVTAX_OUT")


def enabled() -> bool:
    return bool(_OUT_DIR)


def emit(ev: str, **fields: Any) -> None:
    if not _OUT_DIR:
        return
    try:
        rec = {"ev": ev, "ts": time.time(), "pid": os.getpid(), **fields}
        path = os.path.join(_OUT_DIR, f"kvtax_{os.getpid()}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception:
        pass  # measurement must never break serving


class CudaSpan:
    """Times a code region with CUDA events (plus wall clock).

    Falls back to wall-clock-only when CUDA is unavailable in this process.
    ``elapsed()`` synchronizes on the end event, so place spans only around
    regions whose completion you want to await anyway.
    """

    def __init__(self) -> None:
        self._use_cuda = torch.cuda.is_available() and torch.cuda.is_initialized()
        if self._use_cuda:
            self._start = torch.cuda.Event(enable_timing=True)
            self._end = torch.cuda.Event(enable_timing=True)
        self.cuda_ms: float | None = None
        self.wall_ms: float = 0.0

    def __enter__(self) -> "CudaSpan":
        self._t0 = time.perf_counter()
        if self._use_cuda:
            self._start.record()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._use_cuda:
            self._end.record()
            try:
                self._end.synchronize()
                self.cuda_ms = self._start.elapsed_time(self._end)
            except Exception:
                self.cuda_ms = None
        self.wall_ms = (time.perf_counter() - self._t0) * 1000.0
