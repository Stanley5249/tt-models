"""Hidden checks of the repaired cache."""

import subprocess
import sys
from pathlib import Path

from cache import TTLCache


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


clock = Clock()
c = TTLCache(2, 10, clock)
c.set("a", 1)
c.set("b", 2)
assert c.get("a") == 1
c.set("c", 3)
assert c.get("a") == 1 and c.get("b") is None, "reading must refresh the order"

c = TTLCache(2, 10, clock)
c.set("a", 1)
c.set("b", 2)
c.set("b", 3)
assert c.get("a") == 1 and c.get("b") == 3, "setting again must not evict others"
c.set("a", 4)
c.set("c", 5)
assert "b" not in c and "a" in c, "setting again must refresh the order"

clock.now = 0.0
c = TTLCache(2, 10, clock)
c.set("a", None)
clock.now = 6
c.get("a")
clock.now = 10
assert c.get("a", "gone") == "gone", "the time counts from set, and ends at ttl"
assert "a" not in c and len(c) == 0

clock.now = 0.0
c = TTLCache(2, 10, clock)
c.set("old", 1)
clock.now = 5
c.set("new", 2)
c.get("old")
clock.now = 12
c.set("more", 3)
assert c.get("new") == 2 and c.get("more") == 3, "expired entries must go first"
assert len(c) == 2

assert Path("test_cache.py").exists(), "no regression tests"
subprocess.run([sys.executable, "-m", "unittest", "test_cache"], check=True)
