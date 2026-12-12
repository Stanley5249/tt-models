"""Device programs of the Qwen4 decoder (see kernels/)."""

from functools import partial
from pathlib import Path

from tt_models.common.ops import program

kernel = partial(program.kernel, directory=Path(__file__).with_name("kernels"))
