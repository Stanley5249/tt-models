"""Collects messages to send them later."""

from postbox import core


class Outbox:
    """A queue of `core.Msg`."""

    def __init__(self, transport):
        self.transport = transport
        self.waiting = []

    def add(self, to, body):
        """Queue a Msg."""
        self.waiting.append(core.Msg(to, body))

    def flush(self):
        """Send all messages in order and return their ids. A failed one and those after it stay queued."""
        ids = []
        while self.waiting:
            ids.append(core.send(self.waiting[0], self.transport))
            self.waiting.pop(0)
        return ids
