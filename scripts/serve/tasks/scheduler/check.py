"""Hidden checks of the scheduler."""

import hashlib
import subprocess
import sys
from pathlib import Path

from scheduler import CycleError, Scheduler


def build(*jobs):
    s = Scheduler()
    for name, duration, needs, priority in jobs:
        s.add(name, duration, needs, priority)
    return s


s = build(("b", 1, (), 0), ("a", 1, (), 0), ("c", 1, ["a", "a"], 9))
assert s.order() == ["b", "a", "c"], s.order()
try:
    s.add("a", 2)
except ValueError:
    pass
else:
    raise AssertionError("a name twice")
try:
    build(("a", 1, ["nope"], 0)).order()
except KeyError:
    pass
else:
    raise AssertionError("an unknown job")

jobs = [("x", 1, ["c"], 0), ("a", 1, ["b"], 0), ("b", 1, ["c"], 0), ("c", 1, ["a"], 0)]
try:
    build(*jobs, ("free", 1, (), 0)).order()
except CycleError as error:
    cycle, needs = error.cycle, {j[0]: j[2] for j in jobs}
    assert (
        cycle[0] == cycle[-1] and set(cycle) == {"a", "b", "c"} and len(cycle) == 4
    ), cycle
    pairs = list(zip(cycle, cycle[1:]))
    assert all(b in needs[a] for a, b in pairs) or all(a in needs[b] for a, b in pairs)
else:
    raise AssertionError("a cycle")
try:
    build(("own", 1, ["own"], 0)).order()
except CycleError as error:
    assert error.cycle == ["own", "own"], error.cycle
else:
    raise AssertionError("a job that needs itself")

# A high priority job that becomes ready later must not hold back a low one that is ready.
s = build(
    ("a", 4, (), 0), ("top", 1, ["a"], 9), ("low", 2, (), -1), ("late", 1, (), -2)
)
assert s.plan(2) == {"a": 0, "low": 0, "late": 2, "top": 4}, s.plan(2)
assert s.plan(1) == {"a": 0, "top": 4, "low": 5, "late": 7}, s.plan(1)
s = build(("p", 2, (), 0), ("q", 2, (), 0), ("r", 1, (), 0), ("s", 1, ["p"], 5))
assert s.plan(2) == {"p": 0, "q": 0, "s": 2, "r": 2}, s.plan(2)
s = build(("z", 0, (), 0), ("after", 1, ["z"], 3), ("other", 1, (), 0))
assert s.plan(1) == {"z": 0, "after": 0, "other": 1}, s.plan(1)
digest = hashlib.sha256(Path("test_scheduler.py").read_bytes()).hexdigest()
print(digest)
subprocess.run([sys.executable, "-m", "unittest", "test_scheduler"], check=True)
