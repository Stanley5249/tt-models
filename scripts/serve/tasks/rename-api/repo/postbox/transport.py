"""Where messages go."""


class TransportError(Exception):
    """The transport could not take a message. Sending it again may help."""


class MemoryTransport:
    """Keeps messages in a list."""

    def __init__(self):
        self.sent = []

    def push(self, to, body):
        self.sent.append((to, body))
        return len(self.sent)
