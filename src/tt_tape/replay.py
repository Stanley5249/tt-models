"""Save one call of a model function with its real inputs, and run other versions of the function on them later.

A saved call holds the arguments, pickled, with every TTNN tensor replaced by its values per chip and its layout.
The mesh becomes the mesh of the replaying process. Objects of TTNN that pickle cannot copy, such as core
coordinates and memory configs, are rebuilt from their parts.

A replay needs no model: it opens the mesh, puts the tensors back, imports the function from the current source
tree, and runs it. It checks the outputs against those of the real call, then records a trace of the call and
times replays of that trace, which is what a traced model runs.

What a replay cannot see: programs that run beside the call in the model, such as a prefetcher on other cores,
the state of caches and DRAM that neighbors leave, and the cost of the call's own inputs arriving late.
"""

from __future__ import annotations

import io
import json
import pickle
import statistics
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self, override

import torch
import ttnn

from tt_tape.bits import bits
from tt_tape.compare import Diff, measure
from tt_tape.explain import explain
from tt_tape.hook import Hook, resolve
from tt_tape.tap import _compact, _tensors

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@dataclass
class Spec:
    """How to rebuild a device tensor."""

    shape: list[int]
    dtype: str
    layout: str
    memory: dict[str, Any]  # see `memory_parts`
    tile: list[int]
    key: str  # in the values file


class _Pickler(pickle.Pickler):
    def __init__(self, file: Any, saved: Saved) -> None:
        super().__init__(file, protocol=5)
        self.saved = saved

    @override
    def persistent_id(self, obj: Any) -> Any:
        if isinstance(obj, ttnn.Tensor):
            return ("tensor", self.saved.tensor(obj))
        if isinstance(obj, ttnn.MeshDevice):
            return ("mesh", 0)
        return None

    @override
    def reducer_override(self, obj: Any) -> Any:
        cls = type(obj)
        if (
            cls.__module__.split(".")[0] not in _STDLIB
            and "__reduce__" not in vars(cls)
            and hasattr(obj, "__dict__")
            and not isinstance(obj, type)
            and _from_source(cls)
        ):
            # Its state comes back as it was, so an edit of its __init__ would not count.
            self.saved.frozen.add(f"{cls.__module__}.{cls.__qualname__}")
        if isinstance(obj, ttnn.CoreCoord):
            return ttnn.CoreCoord, (obj.x, obj.y)
        if isinstance(obj, ttnn.CoreRange):
            return ttnn.CoreRange, (obj.start, obj.end)
        if isinstance(obj, ttnn.CoreRangeSet):
            return ttnn.CoreRangeSet, (list(obj.ranges()),)
        if isinstance(obj, ttnn.MemoryConfig):
            return memory_config, (memory_parts(obj),)
        return NotImplemented


def memory_parts(config: Any) -> dict[str, Any]:
    """A memory config as JSON. TTNN's own `to_json` loses the shape of an ND shard."""
    out: dict[str, Any] = {
        "buffer": _name(config.buffer_type),
        "layout": _name(config.memory_layout),
    }
    if json.loads(config.to_json()).get("created_with_nd_shard_spec"):
        nd = config.nd_shard_spec
        out["nd"] = {
            "shape": list(nd.shard_shape),
            "grid": _ranges(nd.grid),
            "orientation": _name(nd.orientation),
            "strategy": _name(nd.shard_distribution_strategy),
        }
    elif config.shard_spec is not None:
        shard = config.shard_spec
        out["shard"] = {
            "shape": list(shard.shape),
            "grid": _ranges(shard.grid),
            "orientation": _name(shard.orientation),
        }
    return out


def memory_config(parts: dict[str, Any]) -> Any:
    """The memory config of `memory_parts`."""
    buffer = getattr(ttnn.BufferType, parts["buffer"])
    if nd := parts.get("nd"):
        spec = ttnn.NdShardSpec(
            ttnn.Shape(nd["shape"]),
            _grid(nd["grid"]),
            getattr(ttnn.ShardOrientation, nd["orientation"]),
            getattr(ttnn.ShardDistributionStrategy, nd["strategy"]),
        )
        return ttnn.MemoryConfig(buffer, spec)
    layout = getattr(ttnn.TensorMemoryLayout, parts["layout"])
    shard = None
    if sh := parts.get("shard"):
        shard = ttnn.ShardSpec(
            _grid(sh["grid"]),
            sh["shape"],
            getattr(ttnn.ShardOrientation, sh["orientation"]),
        )
    return ttnn.MemoryConfig(layout, buffer, shard)


def _name(value: Any) -> str:
    return str(value).rsplit(".", 1)[-1]


def _ranges(grid: Any) -> list[list[int]]:
    return [[r.start.x, r.start.y, r.end.x, r.end.y] for r in grid.ranges()]


def _grid(ranges: list[list[int]]) -> Any:
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(a, b), ttnn.CoreCoord(c, d))
            for a, b, c, d in ranges
        ]
    )


_STDLIB = {"builtins", "collections", "functools", "enum", "ttnn", "torch"}


def _from_source(cls: type) -> bool:
    """Whether a class comes from a source tree rather than an installed package."""
    import sys

    file = getattr(sys.modules.get(cls.__module__), "__file__", "") or ""
    return "site-packages" not in file and "/lib/python" not in file


class _Unpickler(pickle.Unpickler):
    def __init__(self, file: Any, tensors: dict[int, Any], mesh: Any) -> None:
        super().__init__(file)
        self.tensors, self.mesh = tensors, mesh

    @override
    def persistent_load(self, pid: Any) -> Any:
        kind, number = pid
        return self.mesh if kind == "mesh" else self.tensors[number]


class Saved:
    """The tensors of a call, numbered by the object that the model passed."""

    def __init__(self) -> None:
        """Nothing yet."""
        self.specs: list[Spec] = []
        self.values: dict[str, list[torch.Tensor]] = {}
        self._numbers: dict[int, int] = {}
        self._keep: list[Any] = []  # so that ids stay unique
        self.frozen: set[str] = (
            set()
        )  # classes of the model whose objects keep their saved state

    def tensor(self, t: Any) -> int:
        """The number of a tensor, which is saved on first sight."""
        if id(t) in self._numbers:
            return self._numbers[id(t)]
        number = len(self.specs)
        self._numbers[id(t)] = number
        self._keep.append(t)
        key = f"t{number}"
        tile = t.tile.tile_shape if t.layout == ttnn.TILE_LAYOUT else [32, 32]
        self.specs.append(
            Spec(
                list(t.shape),
                str(t.dtype).rsplit(".", 1)[-1],
                str(t.layout).rsplit(".", 1)[-1],
                memory_parts(t.memory_config()),
                list(tile),
                key,
            )
        )
        self.values[key] = [
            _compact(ttnn.to_torch(p)) for p in ttnn.get_device_tensors(t)
        ]
        return number


class Capture:
    """Save chosen calls of a function as the model makes them. calls: their numbers from 0."""

    def __init__(self, target: str, folder: Path, calls: set[int]) -> None:
        """See the class."""
        self.target, self.folder, self.calls = target, folder, calls
        self.hook = Hook(target, self._around)
        self.saved: list[Path] = []
        self.seconds = 0.0  # in the model, measured by the host around the eager call
        self.error = ""

    def __enter__(self) -> Self:
        """Install the hook."""
        self.hook.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        """Remove the hook."""
        self.hook.__exit__(*args)

    def _around(
        self,
        number: int,
        function: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if number not in self.calls:
            return function(*args, **kwargs)
        folder = self.folder / f"call-{number}"
        folder.mkdir(parents=True, exist_ok=True)
        saved = Saved()
        buffer = io.BytesIO()
        try:
            _Pickler(buffer, saved).dump((args, kwargs))
        except Exception as error:  # noqa: BLE001, the run goes on without this call
            self.error = f"{type(error).__name__}: {error}"
            return function(*args, **kwargs)
        ttnn.synchronize_device(_mesh(args, kwargs))
        start = time.perf_counter()
        result = function(*args, **kwargs)
        ttnn.synchronize_device(_mesh(args, kwargs))
        self.seconds = time.perf_counter() - start
        outputs = list(_tensors(result))
        written = {  # inputs that the call may have changed, such as caches
            n: [_compact(ttnn.to_torch(p)) for p in ttnn.get_device_tensors(t)]
            for n, t in enumerate(saved._keep)  # noqa: SLF001
        }
        torch.save(
            {
                "inputs": saved.values,
                "outputs": [
                    [_compact(ttnn.to_torch(p)) for p in ttnn.get_device_tensors(t)]
                    for t in outputs
                ],
                "after": {f"t{n}": v for n, v in written.items()},
            },
            folder / "values.pt",
        )
        (folder / "call.pkl").write_bytes(buffer.getvalue())
        meta = {
            "target": self.target,
            "call": number,
            "caller": _caller(),
            "specs": [vars(s) for s in saved.specs],
            "eager_ms": round(self.seconds * 1e3, 3),
            "frozen": sorted(saved.frozen),
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        self.saved.append(folder)
        return result


def _caller() -> str:
    """file:line:function of the model code that made the call."""
    from tt_tape.tap import _stack

    stack = _stack()
    return stack[0] if stack else "?"


def _mesh(args: Any, kwargs: Any) -> Any:
    return next(_tensors((args, kwargs))).device()


@dataclass
class Result:
    """What a replay found."""

    target: str
    outputs: list[Diff]  # against the outputs of the real call
    written: list[Diff]  # inputs that the call changed, against the real call
    trace_ms: float  # per call, from replays of a trace
    spread_ms: float  # standard deviation of the batch means
    eager_ms: float  # one call as the model enqueued it, with the host's work
    setup_s: float  # to put the tensors on the device and import the function
    frozen: list[str]  # classes whose objects came back with their saved state
    explained: dict[str, str] = field(
        default_factory=dict
    )  # by role, see `tt_tape.explain`

    def text(self) -> str:
        """A short summary."""
        wrong = [d.text() for d in (*self.outputs, *self.written) if not d.exact]
        verdict = (
            "equal output" if not wrong else "OUTPUT DIFFERS: " + "; ".join(wrong[:3])
        )
        lines = [
            f"{self.trace_ms:.4f} ms +/- {self.spread_ms:.4f} per call in a trace, {verdict}"
        ]
        lines += [f"{role}: {text}" for role, text in self.explained.items()]
        return "\n".join(lines)


def load(
    folder: Path, mesh: Any
) -> tuple[tuple[Any, ...], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The arguments of a saved call, on the device, and what the real call wrote."""
    meta = json.loads((folder / "meta.json").read_text())
    values = torch.load(folder / "values.pt")
    tensors = {
        n: _put(Spec(**spec), values["inputs"][spec["key"]], mesh)
        for n, spec in enumerate(meta["specs"])
    }
    with (folder / "call.pkl").open("rb") as file:
        args, kwargs = _Unpickler(file, tensors, mesh).load()
    return args, kwargs, values, {"meta": meta, "tensors": tensors}


def _put(spec: Spec, value: list[torch.Tensor], mesh: Any) -> Any:
    dtype = getattr(ttnn, spec.dtype.lower())
    layout = getattr(ttnn, f"{spec.layout}_LAYOUT")
    memory = memory_config(spec.memory)
    tile = ttnn.Tile(spec.tile) if layout == ttnn.TILE_LAYOUT else None
    hosts = [
        ttnn.from_torch(_host_dtype(v, dtype), dtype=dtype, layout=layout, tile=tile)
        for v in value
    ]
    return ttnn.to_device(
        ttnn.from_host_shards(hosts, mesh.shape), mesh, memory_config=memory
    )


def _host_dtype(value: torch.Tensor, dtype: Any) -> torch.Tensor:
    if dtype in (ttnn.uint32, ttnn.int32):
        return value.to(torch.int32)
    if dtype == ttnn.uint16:
        return value.to(torch.int16)
    return value


def replay(
    folder: Path, target: str | None = None, runs: int = 200, batches: int = 5
) -> Result:
    """Run the function of the current source tree on a saved call, check it and time it."""
    started = time.perf_counter()
    meta = json.loads((folder / "meta.json").read_text())
    function = _function(target or meta["target"])
    mesh = _mesh_open[0] if _mesh_open else _open_mesh()
    args, kwargs, values, extra = load(folder, mesh)
    setup = time.perf_counter() - started
    tensors = extra["tensors"]
    before = {
        n: [ttnn.to_torch(p) for p in ttnn.get_device_tensors(t)]
        for n, t in tensors.items()
    }
    ttnn.synchronize_device(mesh)
    start = time.perf_counter()
    result = function(*args, **kwargs)
    ttnn.synchronize_device(mesh)
    eager = time.perf_counter() - start
    outputs = list(_tensors(result))
    got = [
        [_compact(ttnn.to_torch(p)) for p in ttnn.get_device_tensors(t)]
        for t in outputs
    ]
    out_diffs = [
        measure(f"out{n}", ref, mine)
        for n, (ref, mine) in enumerate(zip(values["outputs"], got, strict=False))
    ]
    if len(got) != len(values["outputs"]):
        out_diffs.append(
            Diff(
                "out",
                exact=False,
                note=f"{len(got)} outputs in place of {len(values['outputs'])}",
            )
        )
    explained = {
        d.role: explain(mine, ref).text()
        for d, ref, mine in zip(out_diffs, values["outputs"], got, strict=False)
        if not d.exact and d.shape
    }
    written = []
    for n, t in tensors.items():
        now = [_compact(ttnn.to_torch(p)) for p in ttnn.get_device_tensors(t)]
        changed = any(
            not torch.equal(bits(a), bits(_compact(b)))
            for a, b in zip(now, before[n], strict=True)
        )
        reference = values["after"][f"t{n}"]
        was_changed = any(
            not torch.equal(bits(a), bits(b))
            for a, b in zip(reference, values["inputs"][f"t{n}"], strict=True)
        )
        if changed or was_changed:
            written.append(diff := measure(f"io{n}", reference, now))
            if not diff.exact and diff.shape:
                explained[diff.role] = explain(now, reference).text()
    for t in outputs:
        t.deallocate()
    trace_ms, spread = _time(mesh, function, args, kwargs, runs, batches)
    for t in tensors.values():
        t.deallocate()
    frozen = meta.get("frozen", [])
    return Result(
        meta["target"],
        out_diffs,
        written,
        trace_ms,
        spread,
        eager * 1e3,
        setup,
        frozen,
        explained,
    )


def _time(
    mesh: Any,
    function: Callable[..., Any],
    args: Any,
    kwargs: Any,
    runs: int,
    batches: int,
) -> tuple[float, float]:
    """Mean ms per call over batches of trace replays."""
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    result = function(*args, **kwargs)
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    means = []
    for _ in range(batches):
        start = time.perf_counter()
        for _ in range(runs):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        means.append((time.perf_counter() - start) * 1e3 / runs)
    ttnn.release_trace(mesh, trace)
    for t in _tensors(result):
        t.deallocate()
    return statistics.median(means), statistics.stdev(means) if len(means) > 1 else 0.0


def _function(target: str) -> Callable[..., Any]:
    owner, name, function = resolve(target)
    del owner, name
    return function


def _open_mesh() -> Any:
    """The mesh as the benchmarks open it, so that a warm process keeps it."""
    from tt_models.common.mesh import open_n300

    context = open_n300(trace_region_size=400 << 20)
    mesh = context.__enter__()
    _contexts.append(context)
    _mesh_open.append(mesh)
    return mesh


_contexts: list[Any] = []
_mesh_open: list[Any] = []


def close() -> None:
    """Close what `replay` opened."""
    _mesh_open.clear()
    while _contexts:
        _contexts.pop().__exit__(None, None, None)
