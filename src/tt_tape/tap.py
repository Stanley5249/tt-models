"""Hook every TTNN op of this process, and write what it read and wrote to a tape.

Every TTNN op, `ttnn.generic_op` included, is a `FastOperation`, so one hook on its class sees all of them. An op
reads its tensor arguments and writes the tensors that it returns. An op that returns nothing, and `generic_op`,
may write any tensor that it got, so the recorder reads those again afterwards.

Reading a tensor waits for the device, so a recorded run is slow, and it must not be inside a trace capture. Values
are kept per chip, as the chips hold them.
"""

from __future__ import annotations

import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import torch
import ttnn
from ttnn.decorators import FastOperation

from tt_tape import Diverged
from tt_tape.bits import bits
from tt_tape.compare import Check, Diff, diffs

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tt_tape.tape import Tape, Writer

_TTNN = str(Path(ttnn.__file__).parent) + os.sep
_OWN = str(Path(__file__).parent) + os.sep
_TORCH = str(Path(torch.__file__).parent) + os.sep
WRITES_ALL = {"ttnn.generic_op", "ttnn.experimental.generic_op"}
# Ops whose outputs hold whatever the memory held before: their values say nothing, and differ between runs.
UNSET = {"ttnn.allocate_tensor_on_device", "ttnn.empty", "ttnn.empty_like"}
MB = 1 << 20


def _scope() -> str:
    """The scope path of the model, if it names its parts with `tt_models.common.timeline.scope`."""
    timeline = sys.modules.get("tt_models.common.timeline")
    return "/".join(getattr(timeline, "names", ()))


@dataclass
class Tensor:
    """What a tape says about one tensor of an op."""

    role: str  # in0, in1, ..., out0, or io0 for a tensor that the op may have written
    shape: list[int]
    dtype: str
    layout: str
    memory: str
    address: int
    chips: int
    value: list[torch.Tensor] | None = (
        None  # per chip, None if too large or on the host
    )
    patch: list[torch.Tensor] | None = (
        None  # what the tape stores in place of `value` if `delta` is set
    )
    weight: str = ""  # the file that the tensor came from
    same: str = ""  # "<event>/<role>" of an earlier tensor that held the same value at the same address
    delta: str = ""  # "<event>/<role>" of an earlier value at the same address that `value` only patches

    def meta(self) -> dict[str, Any]:
        """All but the value."""
        out = {k: v for k, v in vars(self).items() if k not in {"value", "patch"}}
        out["kept"] = self.value is not None or bool(self.same)
        return out


@dataclass
class Event:
    """One call of an op."""

    index: int
    op: str
    site: str  # file:function of the model code that called the op
    scope: str
    stack: list[str]  # file:line, innermost first
    occurrence: int = 0  # of the same key before this one
    inputs: list[Tensor] = field(default_factory=list)
    outputs: list[Tensor] = field(default_factory=list)
    seconds: float = 0.0  # host time of the call, without the reading
    diff: list[Diff] = field(default_factory=list)  # against a reference, if any
    forced: list[str] = field(
        default_factory=list
    )  # inputs that got the value of the reference

    def tensor(self, role: str) -> Tensor | None:
        """The tensor of a role, or None."""
        return next((t for t in (*self.inputs, *self.outputs) if t.role == role), None)

    @property
    def key(self) -> str:
        """What identifies the op in another version of the code: line numbers change with edits."""
        return f"{self.op} @ {self.site} [{self.scope}]"


class Recorder:
    """Hook all TTNN ops while it is entered.

    writer: where the events go. reference: a tape to compare with as the run goes, so a run can stop at the first
    op that differs. limit: tensors larger than this per chip keep no value.
    """

    def __init__(
        self,
        writer: Writer | None = None,
        reference: Tape | None = None,
        check: Check | None = None,
        limit: int = 64 * MB,
        only: Callable[[Event], bool] | None = None,
        active: Callable[[], bool] | None = None,
        lockstep: bool = False,
    ) -> None:
        """See the class."""
        self.writer = writer
        self.reference = reference
        self.check = check or Check()
        self.limit = limit
        self.only = only
        self.active = active  # ops outside it are not recorded
        # Give every op the inputs that it had in the reference, so that each op is judged on its own.
        self.lockstep = lockstep and reference is not None
        self.diverged: list[Event] = []  # every op that diverged, in lockstep
        self.count: Counter[str] = Counter()
        self.index = 0
        self.weights: dict[int, str] = {}
        self.last: dict[
            int, tuple[list[torch.Tensor], str]
        ] = {}  # by address: the last value kept
        self.busy = False
        self.reading = 0.0  # seconds spent reading values
        self.first: Event | None = None  # the first event that diverged
        self._call: Any = None
        self._load: Any = None

    def __enter__(self) -> Self:
        """Install the hooks."""
        self._call = FastOperation.__call__
        recorder, call = self, self._call

        def hooked(op: FastOperation, *args: Any, **kwargs: Any) -> Any:
            if recorder.busy or (recorder.active and not recorder.active()):
                busy, recorder.busy = recorder.busy, True
                try:
                    result = call(op, *args, **kwargs)
                finally:
                    recorder.busy = busy
                if (file := kwargs.get("cache_file_name")) and _on_device(result):
                    recorder.weights[result.buffer_address()] = str(file)
                return result
            return recorder.record(op, call, args, kwargs)

        FastOperation.__call__ = hooked  # type: ignore[method-assign]
        self._load = ttnn.load_tensor

        def load(file: Any, *args: Any, **kwargs: Any) -> Any:
            tensor = recorder._load(file, *args, **kwargs)
            if _on_device(tensor):
                recorder.weights[tensor.buffer_address()] = str(file)
            return tensor

        ttnn.load_tensor = load
        return self

    def __exit__(self, *_: object) -> None:
        """Remove the hooks, and finish the tape."""
        FastOperation.__call__ = self._call  # type: ignore[method-assign]
        ttnn.load_tensor = self._load
        if self.writer is not None:
            self.writer.close(
                {
                    "events": self.index,
                    "reading_seconds": round(self.reading, 3),
                    "first_divergence": self.first.index if self.first else None,
                }
            )

    def record(
        self,
        op: FastOperation,
        call: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """Run an op and record it."""
        name = op.python_fully_qualified_name
        stack = _stack()
        event = Event(self.index, name, _site(stack), _scope(), stack)
        event.occurrence = self.count[event.key]
        wanted = self.only is None or self.only(event)
        tensors = list(_tensors((args, kwargs)))
        self.busy = True
        try:
            if wanted:
                event.inputs = [
                    self._describe(event, f"in{n}", t) for n, t in enumerate(tensors)
                ]
                if self.lockstep:
                    self._force(event, tensors)
            start = time.perf_counter()
            result = call(op, *args, **kwargs)
            event.seconds = time.perf_counter() - start
            if (file := kwargs.get("cache_file_name")) and _on_device(result):
                self.weights[result.buffer_address()] = str(
                    file
                )  # a weight from the cache
            if wanted:
                outputs = list(_tensors(result))
                if name in WRITES_ALL or not outputs:
                    seen = {id(t) for t in outputs}
                    written = [
                        t for t in tensors if id(t) not in seen and _on_device(t)
                    ]
                    event.outputs += [
                        self._describe(event, f"io{n}", t)
                        for n, t in enumerate(written)
                    ]
                unset = name in UNSET
                event.outputs += [
                    self._describe(event, f"out{n}", t, unset)
                    for n, t in enumerate(outputs)
                ]
        finally:
            self.busy = False
        self.count[event.key] += 1
        self.index += 1
        if not wanted:
            return result
        if self.reference is not None:
            self._compare(event)
        if self.writer is not None:
            self.writer.add(event)
        if self.reference is not None and self.first is event and self.check.stop:
            raise Diverged(f"op {event.index} {event.key} diverged")
        return result

    def _force(self, event: Event, tensors: list[Any]) -> None:
        """Write the reference's value of every input that differs into the device."""
        assert self.reference is not None
        other = self.reference.find(event.key, event.occurrence)
        if other is None:
            return
        for mine, t in zip(event.inputs, tensors, strict=True):
            theirs = other.tensor(mine.role)
            if mine.value is None or theirs is None or mine.weight:
                continue
            value = theirs.value
            if (
                value is None
                or not _alike(mine.value, value)
                or _patch(mine.value, value) is None
            ):
                continue
            write(t, value)
            mine.value, mine.patch, mine.same, mine.delta = value, None, "", ""
            self.last[mine.address] = value, f"{event.index}/{mine.role}"
            event.forced.append(mine.role)

    def _describe(self, event: Event, role: str, t: Any, unset: bool = False) -> Tensor:
        device = _on_device(t)
        memory = t.memory_config() if device else None
        out = Tensor(
            role,
            list(t.shape),
            str(t.dtype).rsplit(".", 1)[-1],
            str(t.layout).rsplit(".", 1)[-1],
            _memory(memory),
            t.buffer_address() if device else 0,
            len(ttnn.get_device_tensors(t)) if device else 0,
        )
        if not device:
            return out
        out.weight = self.weights.get(out.address, "")
        size = t.buffer_num_pages() * t.buffer_page_size()
        if out.weight or size > self.limit or unset:
            self.last.pop(out.address, None)
            return out
        start = time.perf_counter()
        value = [_compact(ttnn.to_torch(part)) for part in ttnn.get_device_tensors(t)]
        self.reading += time.perf_counter() - start
        last = self.last.get(out.address)
        ref = f"{event.index}/{role}"
        out.value = value
        if last is not None and _alike(last[0], value):
            patch = _patch(last[0], value)
            if patch is None:
                out.same = last[1]
                return out
            if patch[0].numel() * 4 < value[0].numel():
                out.patch, out.delta = patch, last[1]
        self.last[out.address] = value, ref
        return out

    def _compare(self, event: Event) -> None:
        assert self.reference is not None
        other = self.reference.find(event.key, event.occurrence)
        if other is None:
            return
        event.diff = diffs(other, event)
        if self.check.diverges(event):
            self.diverged.append(event)
            if self.first is None:
                self.first = event


def write(t: Any, value: list[torch.Tensor]) -> None:
    """Write a value per chip into a device tensor, in place."""
    hosts = []
    for v in value:
        if t.dtype in (ttnn.uint32, ttnn.int32):
            v = v.to(torch.int32)
        elif t.dtype == ttnn.uint16:
            v = v.to(torch.int16)
        hosts.append(ttnn.from_torch(v, dtype=t.dtype, layout=t.layout, tile=t.tile))
    ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(hosts, t.device().shape), t)


def _alike(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return len(a) == len(b) and all(
        x.shape == y.shape and x.dtype == y.dtype for x, y in zip(a, b, strict=True)
    )


def _patch(
    old: list[torch.Tensor], new: list[torch.Tensor]
) -> list[torch.Tensor] | None:
    """[flat indices of chip 0, values of chip 0, ...] where `new` differs from `old`, or None if it does not.

    Raw bits compare, so NaNs that stay count as equal.
    """
    out: list[torch.Tensor] = []
    for a, b in zip(old, new, strict=True):
        x, y = bits(a).flatten(), bits(b).flatten()
        index = torch.nonzero(x != y).flatten()
        out += [index, b.flatten()[index]]
    return out if any(i.numel() for i in out[::2]) else None


def _compact(value: torch.Tensor) -> torch.Tensor:
    """Block floats come back as float32, but bfloat16 holds them exactly. Torch lacks most ops for uint32."""
    if value.dtype == torch.uint32:
        return value.to(torch.int64)
    if value.dtype == torch.uint16:
        return value.to(torch.int32)
    if value.dtype == torch.float32 and torch.equal(value, value.bfloat16().float()):
        return value.bfloat16()
    return value


def _tensors(value: Any) -> Iterator[Any]:
    """The TTNN tensors in nested arguments, in order."""
    if isinstance(value, ttnn.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _tensors(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _tensors(v)


def _on_device(t: Any) -> bool:
    return isinstance(t, ttnn.Tensor) and t.storage_type() == ttnn.StorageType.DEVICE


def _memory(config: Any) -> str:
    if config is None:
        return "host"
    text = (
        f"{config.buffer_type}".rsplit(".", 1)[-1]
        + " "
        + f"{config.memory_layout}".rsplit(".", 1)[-1]
    )
    shard = config.shard_spec
    if shard is not None:
        text += f" {list(shard.shape)} on {shard.grid.num_cores()} cores"
    return text


def _stack() -> list[str]:
    """file:line of the callers outside TTNN, torch and this package, innermost first."""
    out: list[str] = []
    frame = sys._getframe(2)  # noqa: SLF001
    while frame is not None and len(out) < 6:
        file = frame.f_code.co_filename
        if not file.startswith((_TTNN, _OWN, _TORCH)) and "<frozen" not in file:
            out.append(f"{_short(file)}:{frame.f_lineno}:{frame.f_code.co_qualname}")
        frame = frame.f_back
    return out


def _site(stack: list[str]) -> str:
    """file:function of the innermost caller, which survives edits elsewhere in the file."""
    if not stack:
        return "?"
    file, _, function = stack[0].split(":", 2)
    return f"{file}:{function}"


def _short(file: str) -> str:
    """A path from the package root, so that two trees name the same file alike."""
    parts = Path(file).parts
    for root in ("src", "scripts", "tests"):
        if root in parts:
            return "/".join(parts[len(parts) - parts[::-1].index(root) :])
    return Path(file).name
