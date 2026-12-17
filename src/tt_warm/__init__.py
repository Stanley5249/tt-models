"""Keep a Tenstorrent card open between the runs of Python scripts.."""


class CorruptError(RuntimeError):
    """The results of a command are wrong, because it changed weights on the device."""
