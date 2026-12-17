"""Record what every TTNN op of a run read and wrote, and compare runs op by op.

`tap.Recorder` hooks all TTNN ops of one process and writes a tape: the ops in order, where the model called them,
and the values of their tensors. `compare` finds the first op where two tapes differ. `branch` runs other versions of
one function on the inputs that it had at one call of a real run.
"""


class Diverged(Exception):  # noqa: N818, it ends a run on purpose
    """A run differed from its reference beyond the tolerance, and the recorder stopped it."""
