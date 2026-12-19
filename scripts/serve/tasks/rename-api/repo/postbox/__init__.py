"""Sends messages over a transport."""

from postbox.core import Msg, send
from postbox.outbox import Outbox
from postbox.transport import MemoryTransport, TransportError

__all__ = ["MemoryTransport", "Msg", "Outbox", "TransportError", "send"]
