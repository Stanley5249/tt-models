"""End the process when the device does not answer.

A TTNN call that waits for a hung device may keep Python's lock, and then no Python thread runs. The timer of
`faulthandler` needs no lock. It prints where every thread is and ends the process.

There is one such timer per process, so it always waits for the earliest of the deadlines that are set.
"""

import contextlib
import faulthandler
import threading
import time
from collections.abc import Generator

GRACE = 8  # seconds that an interrupted command, or the cleanup after one, may take

_lock = threading.Lock()
_ends: dict[str, float] = {}  # by name, when the process must end


def start(name: str) -> None:
    """End the process in `GRACE` seconds, unless `cancel(name)` comes first."""
    with _lock:
        _ends.setdefault(name, time.monotonic() + GRACE)
        _arm()


def cancel(name: str) -> None:
    """Forget one deadline. The others still count."""
    with _lock:
        _ends.pop(name, None)
        _arm()


def _arm() -> None:
    if not _ends:
        faulthandler.cancel_dump_traceback_later()
        return
    left = max(min(_ends.values()) - time.monotonic(), 0.01)
    faulthandler.dump_traceback_later(left, exit=True, file=2)


@contextlib.contextmanager
def deadline(name: str) -> Generator[None]:
    """End the process if this block takes too long."""
    start(name)
    try:
        yield
    finally:
        cancel(name)
