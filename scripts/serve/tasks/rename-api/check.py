"""Hidden checks of the renamed package."""

import re
import subprocess
import sys
import warnings
from pathlib import Path

with warnings.catch_warnings():
    warnings.simplefilter("error")
    import postbox
    from postbox import MemoryTransport, Message, Outbox, TransportError, deliver


class Flaky(MemoryTransport):
    def __init__(self, failures):
        super().__init__()
        self.failures = failures
        self.calls = 0

    def push(self, to, body):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise TransportError(self.failures)
        return super().push(to, body)


assert deliver(Message("a", "b"), Flaky(2), retries=2) == 1
for failures, retries, calls in ((1, 0, 1), (3, 2, 3)):
    flaky = Flaky(failures)
    try:
        deliver(Message("a", "b"), flaky, retries=retries)
    except TransportError:
        assert flaky.calls == calls, flaky.calls
    else:
        raise AssertionError("the last error must come through")
try:
    deliver(Message("a", "b"), MemoryTransport(), 1)
except TypeError:
    pass
else:
    raise AssertionError("retries must be keyword-only")
box = Outbox(Flaky(2))
box.add("a", "1")
box.add("b", "2")
assert box.flush(retries=2) == [1, 2]

with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    old = postbox.send(postbox.Msg("a", "b"), MemoryTransport())
assert old == 1 and any(w.category is DeprecationWarning for w in seen), seen
assert "deliver" in Path("README.md").read_text()
assert not re.search(r"\bMsg\(", Path("README.md").read_text())
core = Path("postbox/core.py").read_text() + Path("postbox/outbox.py").read_text()
assert "class Message" in core and "core.send" not in core
subprocess.run([sys.executable, "-m", "unittest"], check=True)
