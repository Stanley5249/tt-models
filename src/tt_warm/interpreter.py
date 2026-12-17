"""Make one process look like a new `python` for every command."""

import atexit
import builtins
import contextlib
import gc
import logging
import os
import random
import runpy
import signal
import site
import subprocess
import sys
import threading
import time
import traceback
import types
import weakref
from pathlib import Path
from typing import Any

# vLLM's engine leaves these two behind. They wait for messages that never come.
IDLE_THREADS = ("process_input_sockets", "process_output_sockets", "tt-warm")


class Interpreter:
    """What a new process has, and how to get back to it."""

    def __init__(self) -> None:
        """Remember what a new process has, after the installed packages that every command needs."""
        import torch
        import ttnn

        self.torch = torch
        self.modules = dict(sys.modules)
        self.path = list(sys.path)
        self.files = self._stamps()
        self.installed = tuple(
            str(Path(p).resolve()) + os.sep
            for p in {
                sys.prefix,
                sys.base_prefix,
                *site.getsitepackages(),
                str(Path(sys.modules["ttnn"].__file__ or "").parent),
            }
        )
        self.threads = torch.get_num_threads()
        self.seed = torch.initial_seed()
        self.exits: list[Any] = []
        self.alive = set(threading.enumerate())
        self.signals = {n: signal.getsignal(n) for n in signal.valid_signals()}
        self.logging = logging.root.level, list(logging.root.handlers)
        # A script may replace a function of these for a test.
        self.functions = [
            (m, {k: v for k, v in vars(m).items() if callable(v)})
            for m in (ttnn, torch, builtins)
        ]
        self.started = time.time()
        root = Path(os.environ.get("TT_METAL_RUNTIME_ROOT") or ttnn.__path__[0])
        self.sources = [p for p in (root / "tt_metal", root / "ttnn/cpp") if p.is_dir()]

    def _stamps(self) -> dict[str, tuple[int, int]]:
        """The files that this process has loaded: modules, and libraries of TTNN."""
        names = {
            f for m in self.modules.values() if (f := getattr(m, "__file__", None))
        }
        for line in Path("/proc/self/maps").read_text().splitlines():
            name = line.split(maxsplit=5)[-1]
            if "tt" in name and ".so" in name:
                names.add(name)
        return {n: _stamp(n) for n in names}

    def outdated(self) -> str:
        """A loaded file that changed on disk, or nothing."""
        # A live process never compiles a kernel again for a new header of tt-metal.
        command = ["find", *self.sources, "-newerct", f"@{self.started}", "-type", "f"]
        command += ["-regex", r".*\.\(h\|hpp\|inl\|cpp\|ld\)", "-print", "-quit"]
        if self.sources:
            found = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
            if found.stdout:
                return found.stdout.strip()
        return next((n for n, stamp in self.files.items() if _stamp(n) != stamp), "")

    def run(self, request: dict[str, Any]) -> int:
        """Run a command, print what it raises, and return its exit code."""
        argv = request["argv"]
        self.output = sys.stdout, sys.stderr
        os.environ.clear()
        os.environ.update(request["env"])
        os.chdir(request["cwd"])
        own = [p for p in request["env"].get("PYTHONPATH", "").split(os.pathsep) if p]
        rest = [p for p in self.path[1:] if p not in own]
        sys.argv = list(argv)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        sys.stdin = open(0, closefd=False)  # noqa: SIM115, the old one has a buffer
        self.torch.set_num_threads(self.threads)
        self.torch.manual_seed(self.seed)
        random.seed()
        register = atexit.register
        setattr(atexit, "register", self._at_exit)  # noqa: B010, another signature
        try:
            if argv[0] == "-m":
                sys.argv = argv[1:]
                sys.path[:] = [request["cwd"], *own, *rest]
                runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
            elif argv[0] == "-c":
                sys.argv = ["-c", *argv[2:]]
                sys.path[:] = ["", *own, *rest]
                exec(compile(argv[1], "<string>", "exec"), {"__name__": "__main__"})  # noqa: S102
            else:
                sys.path[:] = [str(Path(argv[0]).resolve().parent), *own, *rest]
                runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as end:
            if isinstance(end.code, str):
                print(end.code, file=sys.stderr)
            return end.code if isinstance(end.code, int) else int(end.code is not None)
        except KeyboardInterrupt:
            print("interrupted", file=sys.stderr)
            return 130
        except BaseException:  # noqa: BLE001, as at the top of any program
            traceback.print_exc()
            return 1
        finally:
            for function, args, kwargs in reversed(self.exits):
                with contextlib.suppress(Exception):
                    function(*args, **kwargs)
            self.exits.clear()
            setattr(atexit, "register", register)  # noqa: B010
        return 0

    def _at_exit(self, function: Any, *args: Any, **kwargs: Any) -> Any:
        self.exits.append((function, args, kwargs))
        return function

    def clean(self) -> None:
        """Drop everything that came from a source tree, and undo global settings.

        Raises RuntimeError if something stays that could disturb the next command.
        """
        dropped: list[tuple[str, weakref.ref[Any]]] = []
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None) or ""
            if name in self.modules:
                sys.modules[name] = self.modules[name]
            elif not file.startswith(self.installed):
                dropped += [(file, r) for r in _parts(name, module)]
                del sys.modules[name]
                module = None
        sys.stdout, sys.stderr = self.output
        for ref in vars(logging)["_handlerList"]:  # of all loggers
            handler = ref()
            if getattr(getattr(handler, "stream", None), "closed", False):
                handler.stream = sys.stderr  # pytest had replaced it
        self._reset()
        for name in ("last_exc", "last_value", "last_traceback"):  # they hold tensors
            vars(sys).pop(name, None)
        sys.path_importer_cache.clear()
        gc.collect()
        # An installed package can keep a class of a source tree, in a registry. Then an edit needs a new process.
        self.files |= {
            file: _stamp(file) for file, part in dropped if file and part() is not None
        }
        left = [
            thread.name
            for thread in threading.enumerate()
            if thread not in self.alive
            and not any(n in thread.name for n in IDLE_THREADS)
        ]
        if left:
            raise RuntimeError(f"the command left threads: {', '.join(left)}")

    def _reset(self) -> None:
        for number, handler in self.signals.items():
            if signal.getsignal(number) is not handler:
                signal.signal(number, handler)
        logging.disable(logging.NOTSET)
        logging.root.setLevel(self.logging[0])
        logging.root.handlers[:] = self.logging[1]
        self.torch.set_default_dtype(self.torch.float32)
        self.torch.set_default_device(None)
        self.torch.set_grad_enabled(mode=True)
        self.torch.use_deterministic_algorithms(mode=False)
        for module, functions in self.functions:
            for name, function in functions.items():
                if getattr(module, name, None) is not function:
                    setattr(module, name, function)


def _parts(name: str, module: Any) -> list[weakref.ref[Any]]:
    """The functions and classes of a module."""
    values = [
        v for v in vars(module).values() if getattr(v, "__module__", None) == name
    ]
    return [weakref.ref(v) for v in values if isinstance(v, (type, types.FunctionType))]


def _stamp(file: str) -> tuple[int, int]:
    try:
        stat = os.stat(file)  # noqa: PTH116, thousands of them
    except OSError:
        return 0, 0
    return stat.st_mtime_ns, stat.st_size
