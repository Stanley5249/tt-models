"""Names for parts of a model on the flight recorder's timeline.

tt-metal's flight recorder stores every op with its time. A scope around the code that enqueues
the ops, or that captures them in a trace, tells which layer they belong to, for every later
replay of that trace. Without a recorder a scope only keeps its name in `names`, for tools
such as tt-tape that watch ops as they are enqueued.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

names: list[str] = []  # the scopes that are open now, outermost first


def _find() -> Any:
    from ttnn import _ttnn

    recorder = getattr(_ttnn, "flight_recorder", None)
    return recorder if recorder is not None and recorder.enabled() else None


@contextmanager
def scope(name: str) -> Generator[None]:
    """Name the ops of the block. Nested scopes form a path."""
    names.append(name)
    try:
        with span("scope", text=name):
            yield
    finally:
        names.pop()


@contextmanager
def span(name: str, *args: int, text: str = "") -> Generator[None]:
    """Record the block, with up to four numbers and a short text."""
    recorder = _find()
    if recorder is None:
        yield
        return
    start = recorder.now_ns()
    try:
        yield
    finally:
        recorder.span(name, start, recorder.now_ns(), [*args, 0, 0, 0, 0][:4], text)
