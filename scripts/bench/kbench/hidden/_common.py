"""What every hidden grader shares: the tree to grade, the result file and the timer.

usage: python hidden/<task>.py TREE OUT_JSON

The grader imports the tree's `tt_models` ahead of the installed one and writes
{"correct": bool, "checks": [...], "perf": {metric: value}, "error": str} to OUT_JSON.
"""

from __future__ import annotations

import json
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

TREE = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
for name in [m for m in sys.modules if m.split(".")[0] == "tt_models"]:
    del sys.modules[name]

import torch  # noqa: E402
import ttnn  # noqa: E402
from optime import TRACE_REGION, time_op  # noqa: E402,F401


class Result:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.perf: dict[str, float] = {}
        self.error = ""

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}", flush=True)
        return bool(ok)

    def attempt(self, name: str, body: Callable[[], tuple[bool, str] | bool]) -> bool:
        """Run one check; an exception fails it and is kept as its detail."""
        try:
            got = body()
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)[-1]
            detail = f"{type(e).__name__}: {e} at {Path(tb.filename).name}:{tb.lineno} {tb.line}"[
                :600
            ]
            if "timeout" in detail.lower() or "hang" in detail.lower():
                self.error = detail
                raise
            return self.check(name, False, detail)
        ok, detail = got if isinstance(got, tuple) else (got, "")
        return self.check(name, ok, detail)

    @property
    def correct(self) -> bool:
        return (
            bool(self.checks) and all(c["ok"] for c in self.checks) and not self.error
        )


def main(body: Callable[[Result], None]) -> None:
    res = Result()
    if not (TREE / "src/tt_models").exists():
        res.error = "no src/tt_models in the tree"
    else:
        import tt_models

        assert Path(tt_models.__file__).is_relative_to(TREE), tt_models.__file__
        try:
            body(res)
        except Exception:  # noqa: BLE001
            res.error = res.error or traceback.format_exc()[-3000:]
    OUT.write_text(
        json.dumps(
            {
                "correct": res.correct,
                "checks": res.checks,
                "perf": res.perf,
                "error": res.error,
            },
            indent=1,
        )
        + "\n"
    )
    print(
        json.dumps(
            {"correct": res.correct, "perf": res.perf, "error": res.error[-300:]}
        )
    )


def put(
    mesh: ttnn.MeshDevice,
    t: torch.Tensor,
    dtype: ttnn.DataType = ttnn.bfloat16,
    layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    memory: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
) -> ttnn.Tensor:
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=memory,
    )


def chips(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(p).float() for p in ttnn.get_device_tensors(t)]


def count_ops(call: Callable[[], Any]) -> tuple[Any, list[str]]:
    """Call and list the TTNN operations it ran."""
    from ttnn.decorators import FastOperation

    called: list[str] = []
    real = FastOperation.__call__

    def counted(self: FastOperation, *args: object, **kwargs: object) -> object:
        called.append(self.python_fully_qualified_name)
        return real(self, *args, **kwargs)

    FastOperation.__call__ = counted
    try:
        return call(), called
    finally:
        FastOperation.__call__ = real


def one_program(called: list[str]) -> tuple[bool, str]:
    allowed = {"ttnn.generic_op", "ttnn.allocate_tensor_on_device"}
    return called.count("ttnn.generic_op") == 1 and set(called) <= allowed, str(called)


FROZEN = Path(__file__).with_name("frozen.json")


def limits(task: str) -> dict[str, float]:
    """Upper limits of secondary metrics that a version must not exceed, frozen from the starter."""
    if not FROZEN.exists():
        return {}
    return json.loads(FROZEN.read_text()).get(task, {})


def no_slower(res: Result, task: str) -> None:
    """Fail the metrics that exceed their frozen limit."""
    for metric, most in limits(task).items():
        if metric in res.perf:
            res.check(
                f"{metric} <= {most:g}",
                res.perf[metric] <= most,
                f"{res.perf[metric]:.2f}",
            )
