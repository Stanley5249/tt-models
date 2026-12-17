"""Run `vllm serve` with its engine in the warm process: `tt-warm serve MODEL --port 8000`.

vLLM starts its engine as a child process. Here, that child is a client of the worker, which runs the engine. So vLLM
starts, watches and stops the child as usual.
"""

import multiprocessing
import os
import pickle
import signal
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any


class Context:
    """A multiprocessing context whose processes run their target in the worker."""

    def __init__(self) -> None:
        """Start clients as vLLM would start engines."""
        self.real = multiprocessing.get_context("spawn")

    def Process(  # noqa: N802, the name that multiprocessing uses
        self, *, target: Callable[..., None], name: str, kwargs: dict[str, Any]
    ) -> Any:
        """Make a client. It stays small, because it never loads the arguments."""
        return self.real.Process(
            target=forward, name=name, args=(name, pickle.dumps((target, kwargs)))
        )


def forward(name: str, call: bytes) -> None:
    """Run a pickled call in the worker, and end as it ends."""
    from tt_warm.client import run

    def stop(_signal: int, _frame: FrameType | None) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with tempfile.NamedTemporaryFile(prefix="tt-warm-") as file:
        file.write(call)
        file.flush()
        sys.exit(run(["-m", "tt_warm.serving", "engine", name, file.name]))


def engine(name: str, file: str) -> None:
    """Run the call, in the worker."""
    from vllm import plugins
    from vllm.v1.engine.core import EngineCoreProc

    # The models register themselves once per process, but this process has new ones for every command.
    plugins.plugins_loaded = False
    multiprocessing.current_process().name = name
    target, kwargs = pickle.loads(Path(file).read_bytes())  # noqa: S301, our own file
    real = EngineCoreProc.shutdown

    def shutdown(self: EngineCoreProc) -> None:
        real(self)
        # Its socket threads wait until the process ends, and they hold the engine. So it must let go of the model.
        vars(self).clear()

    setattr(EngineCoreProc, "shutdown", shutdown)  # noqa: B010
    try:
        target(**kwargs)
    finally:
        setattr(EngineCoreProc, "shutdown", real)  # noqa: B010


def main() -> None:
    """Start the engine, or the server."""
    if sys.argv[1:2] == ["engine"]:
        engine(*sys.argv[2:])
        return
    from vllm.entrypoints.cli.main import main as vllm
    from vllm.v1.engine import utils

    setattr(utils, "get_mp_context", Context)  # noqa: B010
    sys.argv = ["vllm", *sys.argv[1:]]
    vllm()


if __name__ == "__main__":
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    main()
