"""One decode step of a causal convolution (kernels/convolve_*.cpp)."""

import ttnn

from tt_models.common.ops.program import accessor_args, cb, compute_config, core_set
from tt_models.models.inkling2.ops import kernel
from tt_models.models.inkling2.ops.attend import RECORD, split

TAPS = 4


def convolve_step(
    x: ttnn.Tensor, state: ttnn.Tensor, taps: ttnn.Tensor, parts: ttnn.Tensor
) -> ttnn.Tensor:
    """Convolve one tile row and advance the state of the live sequences.

    x [1, 1, 32, C] holds sequence b in row b. state [1, 1, 96, C] holds its input `lag` steps ago in row
    (lag - 1) * 32 + b, and taps [1, 4, 1, C] the factor per lag. parts: the `parts_page` of the step.
    """
    mesh = x.device()
    width, count = x.shape[3] // ttnn.TILE_SIZE, parts.shape[3] // RECORD
    out = ttnn.allocate_tensor_on_device(
        x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG
    )
    work = split(width, mesh)
    where = core_set(c for c, _, _ in work)
    most = max(n for _, _, n in work)
    read = [t.buffer_address() for t in (x, state, taps, parts)]
    kernels = [
        kernel(
            "convolve_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [width, count, *accessor_args(x, state, taps, parts)],
            {c: [*read, first, n] for c, first, n in work},
        ),
        kernel(
            "tiles_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            accessor_args(out),
            {c: [out.buffer_address(), first, n] for c, first, n in work},
        ),
        kernel(
            "convolve_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3),
            (),
            {c: [n] for c, _, n in work},
        ),
    ]
    cbs = [
        cb(0, most * TAPS, ttnn.bfloat16, where),
        cb(1, most * TAPS, ttnn.bfloat16, where),
        cb(2, 1, ttnn.uint32, where, 4 * RECORD * count),
        cb(16, most, ttnn.bfloat16, where),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([x, state, taps, parts, out], program)
