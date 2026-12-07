"""Tile-column programs for residual stream mixing and GDN convolution."""

from pathlib import Path

import ttnn

from tt_models.models.gemma4.ops.norm import f32_bits
from tt_models.models.gemma4.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    kernel,
)

KERNELS = Path(__file__).with_name("kernels")


def stream_mix(normed: ttnn.Tensor, gates: ttnn.Tensor, streams: int) -> ttnn.Tensor:
    """Multiply the gates and average the streams on the mesh."""
    rows = normed.shape[-2]
    width = normed.shape[-1] // streams
    return _reduce_columns(
        (normed, gates),
        ttnn.Shape([1, 1, rows, width]),
        streams,
        "stream_mix_reader.cpp",
        [streams, width // 32, -(-rows // 32)],
        scale=1.0 / streams,
    )


def convolve(current, history, weights):
    """Filter one or two new tokens, keeping the original history intact."""
    return _reduce_columns(
        (*history, current, *weights),
        current.shape,
        len(weights),
        "gdn_conv_reader.cpp",
        [current.shape[-1] // 32, current.shape[-2], len(weights)],
    )


def _reduce_columns(inputs, shape, count, reader, reader_args, *, scale=None):
    mesh = inputs[0].device()
    tiles = (shape[-1] // 32) * -(-shape[-2] // 32)
    cores = grid_cores(mesh, tiles)
    where = core_set(cores)
    out = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    addresses = [t.buffer_address() for t in inputs]
    tasks = {core: (i, len(cores)) for i, core in enumerate(cores)}
    kernels = [
        kernel(
            str(KERNELS / reader),
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_args + accessor_args(*inputs),
            {c: [*addresses, *t] for c, t in tasks.items()},
        ),
        kernel(
            str(KERNELS / "tile_columns_compute.cpp"),
            where,
            compute_config(ttnn.MathFidelity.HiFi3),
            [count, tiles] if scale is None else [count, tiles, f32_bits(scale)],
            tasks,
            defines=[("QWEN_GDN_SILU", "1")] if scale is None else [],
        ),
        kernel(
            str(KERNELS / "tile_columns_writer.cpp"),
            where,
            ttnn.WriterConfigDescriptor(),
            [tiles] + accessor_args(out),
            {c: [out.buffer_address(), *t] for c, t in tasks.items()},
        ),
    ]
    buffers = [cb(i, count, ttnn.bfloat16, where) for i in range(2)]
    buffers.append(cb(16, 1, ttnn.bfloat16, where))
    ttnn.generic_op(
        [*inputs, out],
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers),
    )
    return out
