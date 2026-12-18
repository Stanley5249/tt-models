"""Keep the mesh and the weights of one run for the next one.

A script opens, uses and closes its mesh as usual. Here, opening gives it the mesh that is open already if the
options are the same, and closing only cleans up. A weight that the last run loaded from the same file is still in
DRAM.
"""

import functools
import gc
import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ttnn

from tt_warm import CorruptError, kernels
from tt_warm.checksum import Range, checksum
from tt_warm.client import users
from tt_warm.deadline import deadline

type FileKey = tuple[str, int, int, int]


@dataclass
class Stats:
    """What a run could reuse."""

    mesh_reused: bool = False
    weights_reused: int = 0
    weights_loaded: int = 0
    kernels: set[str] = field(default_factory=set)


@dataclass
class Weight:
    """A tensor from a file, and what its memory must still hold."""

    tensor: Any
    range: Range
    sum: int


class UncleanError(RuntimeError):
    """The device holds something that the next run must not see."""


class Resident:
    """The mesh of this process, and what outlives a run on it."""

    def __init__(self, marker: Path) -> None:
        """Nothing is open yet. Call `install` once. marker: a file that exists while the card is open."""
        self.marker = marker
        self.mesh: Any = None
        self.options = ""
        self.fabric: tuple[Any, ...] = ()
        self.wanted_fabric: tuple[Any, ...] = ()
        self.weights: dict[FileKey, Weight] = {}
        self.used: set[FileKey] = set()  # by this run
        self.taken: set[FileKey] = set()  # since the run opened its mesh
        self.traces: list[Any] = []
        self.managers: list[Any] = []
        self.base: dict[str, int] = {}
        self.frozen: dict[str, str] = {}
        self.hang = 0.0
        self.stats = Stats()
        self.cores = os.sched_getaffinity(0)
        self.core = max(self.cores, key=_speed)
        self.others: set[int] = set()  # processes that used the card before
        self.reader = 0  # TTNN's thread that waits for the device
        self._real: dict[str, Callable[..., Any]] = {}

    # -- the functions that a script calls ---------------------------------------

    def install(self) -> None:
        """Put these functions in the place of TTNN's."""
        native = ttnn._ttnn  # noqa: SLF001
        self._replace("set_fabric_config", self._set_fabric, ttnn, native.fabric)
        self._replace("open_mesh_device", self._open, native.multi_device)
        self._replace("close_mesh_device", self._close, native.multi_device)
        self._replace("load_tensor_flatbuffer", self._load, native.tensor)
        self._replace("begin_trace_capture", self._begin_trace, ttnn)
        self._replace("end_trace_capture", self._end_trace, ttnn)
        self._replace("release_trace", self._release_trace, ttnn)
        self._replace("create_sub_device_manager", self._manager(), ttnn.MeshDevice)
        for name in ("open_device", "CreateDevice", "CreateDevices"):
            if hasattr(native.device, name):
                self._replace(
                    name, functools.partial(self._foreign, name), native.device
                )
        resident = self

        class KernelDescriptor(ttnn.KernelDescriptor):
            """TTNN's, with the source in a folder that its contents name."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                if isinstance(source := kwargs.get("kernel_source"), str):
                    kwargs["kernel_source"] = resident.freeze(source)
                super().__init__(*args, **kwargs)

        ttnn.KernelDescriptor = KernelDescriptor

    def _replace(self, name: str, function: Callable[..., Any], *modules: Any) -> None:
        self._real[name] = getattr(modules[0], name)
        for module in modules:
            setattr(module, name, function)

    def freeze(self, source: str) -> str:
        """The path to build a kernel from. A file keeps the contents that it had at its first use in a run."""
        if source not in self.frozen:
            path = Path(source)
            # TTNN finds the rest, its own kernels, and takes source code as well.
            local = path.is_absolute() and path.is_file()
            self.frozen[source] = str(kernels.freeze(path)) if local else source
            self.stats.kernels.add(self.frozen[source])
            if local:
                # A hang report names the source, not the copy, see `tt_warm.hang`.
                with self.marker.with_name("kernels.jsonl").open("a") as file:
                    file.write(json.dumps([self.frozen[source], source]) + "\n")
        return self.frozen[source]

    def _set_fabric(self, *args: Any, **kwargs: Any) -> None:
        self.wanted_fabric = (args, kwargs)

    def _open(self, *args: Any, **kwargs: Any) -> Any:
        options = repr((args, sorted((k, _describe(v)) for k, v in kwargs.items())))
        if self.mesh is not None:
            if (options, repr(self.wanted_fabric)) == (self.options, repr(self.fabric)):
                self.stats.mesh_reused = True
                return self.mesh
            self.shut()
        if self.wanted_fabric:
            self._real["set_fabric_config"](
                *self.wanted_fabric[0], **self.wanted_fabric[1]
            )
        self.marker.touch()
        self.others = set(users())
        self.mesh = self._real["open_mesh_device"](*args, **kwargs)
        self.options, self.fabric = options, self.wanted_fabric
        self.base = self._allocated()
        self.reader = _busiest(lambda: ttnn.synchronize_device(self.mesh))
        self.watch(self.hang)
        return self.mesh

    def watch(self, seconds: float) -> None:
        """Count a program as hung after `seconds` without progress, 0 for never. See `tt_warm.hang`."""
        self.hang = seconds
        if self.mesh is not None:
            ttnn.device.SetOperationTimeoutSeconds(self.mesh, seconds)

    def _close(self, mesh: Any) -> None:
        if mesh is self.mesh:
            # A script that failed between two programs can leave one that waits for the other for ever.
            with deadline("close"):
                self._tidy()
                if self._intact():  # else `end` reports it
                    self.taken.clear()
        else:
            self._real["close_mesh_device"](mesh)

    def _foreign(self, name: str, *_args: Any, **_kwargs: Any) -> Any:
        """Another way to open the card. It gets the card for itself."""
        self.shut()
        raise UncleanError(
            f"ttnn {name} does not work in a warm process: use a mesh, or --fresh"
        )

    def _load(self, file: Any, device: Any = None, **kwargs: Any) -> Any:
        if kwargs or device is None or device is not self.mesh:
            kwargs["device"] = device
            return self._real["load_tensor_flatbuffer"](file, **kwargs)
        path = Path(file).resolve()
        stat = path.stat()
        key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if key in self.taken:  # the script wants a second copy
            return self._real["load_tensor_flatbuffer"](file, device=device)
        weight = self.weights.get(key)
        if weight is not None and weight.tensor.is_allocated():
            self.stats.weights_reused += 1
        else:
            if not self.stats.weights_loaded:
                # Another model needs the room. A variant of the last one keeps what both use.
                folders = {Path(k[0]).parent for k in self.used}
                self._evict(lambda k: Path(k[0]).parent in folders)
            weight = self._read(file)
            self.weights[key] = weight
            self.stats.weights_loaded += 1
        self.used.add(key)
        self.taken.add(key)
        return weight.tensor

    def _read(self, file: Any) -> Weight:
        before = self._allocated()["DRAM"]
        tensor = self._real["load_tensor_flatbuffer"](file, device=self.mesh)
        place = tensor.buffer_address(), self._allocated()["DRAM"] - before
        return Weight(tensor, place, checksum(self.mesh, [place]))

    def _begin_trace(self, mesh: Any, *args: Any, **kwargs: Any) -> Any:
        trace = self._real["begin_trace_capture"](mesh, *args, **kwargs)
        self.traces.append(trace)
        return trace

    def _end_trace(self, *args: Any, **kwargs: Any) -> None:
        self._real["end_trace_capture"](*args, **kwargs)
        # A step wakes TTNN's reader, which wakes this thread. On one core, a step of Gemma 4 takes 9.416 ms, the
        # same in every run. On two it takes 9.49 to 9.70, as the cores happen to be.
        for thread in (0, self.reader):
            os.sched_setaffinity(thread, {self.core})

    def _manager(self) -> Callable[..., Any]:
        def create(mesh: Any, *args: Any, **kwargs: Any) -> Any:
            manager = self._real["create_sub_device_manager"](mesh, *args, **kwargs)
            self.managers.append(manager)
            return manager

        return create

    def _release_trace(self, mesh: Any, trace: Any) -> None:
        self._real["release_trace"](mesh, trace)
        self.traces = [t for t in self.traces if t is not trace and t != trace]

    # -- between runs --------------------------------------------------------------

    def begin(self) -> None:
        """Forget what the last run used, and look at kernel sources again."""
        self.stats = Stats()
        self.used.clear()
        self.taken.clear()
        self.frozen.clear()
        self.wanted_fabric = ()
        for thread in {0, self.reader}:
            os.sched_setaffinity(thread, self.cores)

    def end(self) -> None:
        """Free all that the run left. Raises `UncleanError` if something stays."""
        self._evict(lambda key: key in self.used)
        if self.mesh is None:
            return
        self._tidy()
        kept = {"L1": 0, "DRAM": sum(w.range[1] for w in self._kept())}
        for kind, now in self._allocated().items():
            if extra := now - self.base[kind] - kept[kind]:
                raise UncleanError(f"{extra} bytes of {kind} per bank are still in use")
        if not self._intact():
            raise CorruptError("the command changed weights in DRAM")
        self.mesh.clear_program_cache()

    def shut(self) -> None:
        """Close the mesh for real."""
        if self.mesh is None:
            return
        self._tidy()
        self.weights.clear()
        self.used.clear()
        mesh, self.mesh, self.reader = self.mesh, None, 0
        self._real["close_mesh_device"](mesh)
        if self.fabric:
            self._real["set_fabric_config"](ttnn.FabricConfig.DISABLED)
        self.marker.unlink()

    def _kept(self) -> list[Weight]:
        return [w for w in self.weights.values() if w.tensor.is_allocated()]

    def _intact(self) -> bool:
        kept = self._kept()
        found = checksum(self.mesh, [w.range for w in kept])
        return found == sum(w.sum for w in kept) % 2**32

    def _tidy(self) -> None:
        ttnn.synchronize_device(self.mesh)
        for trace in self.traces:
            self._real["release_trace"](self.mesh, trace)
        self.traces = []
        self.mesh.clear_loaded_sub_device_manager()
        for manager in self.managers:
            self.mesh.remove_sub_device_manager(manager)
        self.managers = []
        gc.collect()
        self.mesh.clear_program_cache()

    def _evict(self, keep: Callable[[FileKey], bool]) -> None:
        self.weights = {k: t for k, t in self.weights.items() if keep(k)}

    def _allocated(self) -> dict[str, int]:
        """Allocated bytes per bank."""
        return {
            name: ttnn.get_memory_view(self.mesh, kind).total_bytes_allocated_per_bank
            for name, kind in (
                ("DRAM", ttnn.BufferType.DRAM),
                ("L1", ttnn.BufferType.L1),
            )
        }


def _describe(value: Any) -> str:
    """Options that name themselves by address never compare equal, so the mesh opens again."""
    if hasattr(value, "axis") and hasattr(value, "type"):
        return f"{value.type} {value.axis}"
    return repr(value)


def _speed(core: int) -> int:
    """How fast a CPU core can run. Some processors have two kinds."""
    try:
        return int(
            Path(
                f"/sys/devices/system/cpu/cpu{core}/cpufreq/cpuinfo_max_freq"
            ).read_text()
        )
    except (OSError, ValueError):
        return 0


def _busiest(work: Callable[[], None]) -> int:
    """The other thread of this process that works the most for some work."""
    own = threading.get_native_id()

    def used() -> dict[int, int]:
        tasks = [t for t in Path("/proc/self/task").iterdir() if int(t.name) != own]
        return {
            int(t.name): int((t / "schedstat").read_text().split()[0]) for t in tasks
        }

    before = used()
    for _ in range(50):
        work()
    after = used()
    return max(after, key=lambda t: after[t] - before.get(t, 0))
