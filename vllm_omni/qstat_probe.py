# SPDX-License-Identifier: Apache-2.0
"""Per-scheduling-step queue/utilization probes (vllm-mot motivation exp #2).

Zero-overhead unless QSTAT_OUT points at a directory. Events are buffered and
flushed every FLUSH_EVERY events or FLUSH_SECS seconds (plus atexit), so the
engine hot loops are not slowed by per-event fsyncs. One jsonl file per
process: qstat_<role>_<pid>.jsonl. Timestamps are epoch time.time() so the
two engines' processes can be aligned offline.
"""
from __future__ import annotations

import atexit
import json
import os
import threading
import time
from typing import Any

_OUT_DIR = os.environ.get("QSTAT_OUT")
FLUSH_EVERY = 200
FLUSH_SECS = 2.0

_lock = threading.Lock()
_buf: list[str] = []
_last_flush = time.time()
_role = "unknown"
_ctx = threading.local()


def enabled() -> bool:
    return bool(_OUT_DIR)


def set_role(role: str) -> None:
    """Tag this process's event file (e.g. 'ar' / 'dit')."""
    global _role
    _role = role


def set_ctx(request_id: str | None) -> None:
    """Thread-local current request id (for probes deep in model code)."""
    _ctx.req = request_id


def get_ctx() -> str | None:
    return getattr(_ctx, "req", None)


def _flush_locked() -> None:
    global _buf, _last_flush
    if not _buf:
        return
    path = os.path.join(_OUT_DIR, f"qstat_{_role}_{os.getpid()}.jsonl")
    try:
        with open(path, "a") as f:
            f.write("".join(_buf))
    except Exception:
        pass
    _buf = []
    _last_flush = time.time()


def emit(ev: str, **fields: Any) -> None:
    if not _OUT_DIR:
        return
    try:
        rec = {"ev": ev, "ts": time.time(), **fields}
        line = json.dumps(rec, default=str) + "\n"
        with _lock:
            _buf.append(line)
            if len(_buf) >= FLUSH_EVERY or (time.time() - _last_flush) > FLUSH_SECS:
                _flush_locked()
    except Exception:
        pass


def flush() -> None:
    if not _OUT_DIR:
        return
    with _lock:
        _flush_locked()


atexit.register(flush)
