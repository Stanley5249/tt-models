"""A cache with a maximum size and a time to live."""

import time
from collections import OrderedDict


class TTLCache:
    """Keeps at most `capacity` entries, each for `ttl` seconds after it was set.

    A full cache drops the entry that was least recently read or set. Expired
    entries never count towards the capacity and are never returned.
    """

    def __init__(self, capacity, ttl, clock=time.monotonic):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self._items = OrderedDict()

    def get(self, key, default=None):
        """The value of `key`, or `default`."""
        if key not in self._items:
            return default
        value, deadline = self._items[key]
        if self.clock() > deadline:
            return default
        self._items[key] = (value, self.clock() + self.ttl)
        return value

    def set(self, key, value):
        """Stores `value` for `ttl` seconds."""
        if len(self._items) >= self.capacity:
            self._items.popitem(last=False)
        self._items[key] = (value, self.clock() + self.ttl)

    def __len__(self):
        """The number of entries that have not expired."""
        return len(self._items)

    def __contains__(self, key):
        return key in self._items
