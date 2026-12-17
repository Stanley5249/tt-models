"""End the process when the device does not answer.

A TTNN call that waits for a hung device may keep Python's lock, and then no Python thread runs. The timer of
`faulthandler` needs no lock. It prints where every thread is and ends the process.
"""

import contextlib
import faulthandler
from collections.abc import Generator

GRACE = 8  # seconds that an interrupted command, or the cleanup after one, may take


def start() -> None:
    """End the process in `GRACE` seconds, unless `cancel` comes first."""
    faulthandler.dump_traceback_later(GRACE, exit=True, file=2)


cancel = faulthandler.cancel_dump_traceback_later


@contextlib.contextmanager
def deadline() -> Generator[None]:
    """End the process if this block takes too long."""
    start()
    try:
        yield
    finally:
        cancel()
