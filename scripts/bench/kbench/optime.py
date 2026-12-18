"""Time a device op the way the kernel benchmark grades it.

A trace holds `per_trace` calls of the op. The timer replays it in batches and returns the median time per call. Trace
replay leaves out the Python work of building a program, so the time is close to device time plus dispatch gaps.

This file is copied into every task workspace unchanged, so agents measure with the grader's method.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import ttnn

TRACE_REGION = 256 << 20


@dataclass
class Timing:
    us: float  # median per call
    spread: float  # (max - min) / median over batches
    batches: list[float]

    def text(self) -> str:
        return f"{self.us:.2f} us per call, spread {100 * self.spread:.1f}% over {len(self.batches)} batches"


def _keep(*_args: object, **_kw: object) -> None:
    """Stands in for `Tensor.deallocate` while an op is timed."""


def _free(result: Any) -> None:
    if isinstance(result, ttnn.Tensor):
        ttnn.deallocate(result)
    elif isinstance(result, (list, tuple)):
        for r in result:
            _free(r)


def time_op(
    mesh: ttnn.MeshDevice,
    call: Callable[[], Any],
    per_trace: int = 10,
    replays: int = 20,
    batches: int = 7,
) -> Timing:
    """Median us per call of `call`, which must run the op on the same inputs every time.

    Ops that free their inputs keep them while they are timed, so every call reads the same tensors.
    """
    free = ttnn.Tensor.deallocate
    ttnn.Tensor.deallocate = _keep
    try:
        return _time(mesh, call, per_trace, replays, batches)
    finally:
        ttnn.Tensor.deallocate = free


def _time(
    mesh: ttnn.MeshDevice,
    call: Callable[[], Any],
    per_trace: int,
    replays: int,
    batches: int,
) -> Timing:
    _free(call())
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    results = [call() for _ in range(per_trace)]
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        means = []
        for _ in range(batches):
            start = time.perf_counter()
            for _ in range(replays):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            means.append((time.perf_counter() - start) * 1e6 / (replays * per_trace))
    finally:
        ttnn.release_trace(mesh, trace)
        _free(results)
    mid = statistics.median(means)
    return Timing(mid, (max(means) - min(means)) / mid, means)
