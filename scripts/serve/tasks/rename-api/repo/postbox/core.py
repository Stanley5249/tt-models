"""Messages and how to send them."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Msg:
    """A text for somebody."""

    to: str
    body: str


def send(msg, transport):
    """Sends a Msg and returns the id that the transport gives it."""
    if not msg.to:
        raise ValueError("a Msg needs a recipient")
    return transport.push(msg.to, msg.body)
