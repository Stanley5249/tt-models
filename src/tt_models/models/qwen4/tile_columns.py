"""Tile-column programs for residual stream mixing and GDN convolution."""

from pathlib import Path

import ttnn

from tt_models.models.gemma4.ops.norm import f32_bits
from tt_models.models.gemma4.ops.program import (
    accessor_args,
    cb,
    compute_config,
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


def inject_streams(residual, block, projected, gate_start: int):
    """Apply the projected injection gate to the block and add each stream."""
    mesh = residual.device()
    columns = residual.shape[-1] // 32
    rows = residual.shape[-2]
    tiles = columns * -(-rows // 32)
    grid, where = _worker_grid(mesh)
    out = ttnn.allocate_tensor_on_device(
        residual.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh
    )
    inputs = (residual, block, projected)
    reader_args = [
        tiles,
        columns,
        block.shape[-1] // 32,
        projected.padded_shape[-1] // 32,
        gate_start // 32,
        rows,
    ]
    kernels = [
        _column_kernel(
            "stream_inject_reader.cpp",
            grid,
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_args + accessor_args(*inputs),
            inputs,
        ),
        _column_kernel(
            "stream_inject_compute.cpp",
            grid,
            where,
            compute_config(ttnn.MathFidelity.HiFi3),
            [tiles],
        ),
        _writer(out, grid, where, tiles),
    ]
    buffers = [cb(i, 1, ttnn.bfloat16, where) for i in (*range(6), 16)]
    ttnn.generic_op(
        [*inputs, out],
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers),
    )
    return out


def _worker_grid(mesh):
    grid = mesh.compute_with_storage_grid_size()
    cores = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))
    return grid, ttnn.CoreRangeSet([cores])


def _column_kernel(name, grid, where, config, compile_args, tensors=(), *, defines=()):
    descriptor = kernel(
        str(KERNELS / name),
        where,
        config,
        [grid.x, grid.x * grid.y, *compile_args],
        defines=defines,
    )
    descriptor.common_runtime_args = [tensor.buffer_address() for tensor in tensors]
    return descriptor


def _writer(out, grid, where, tiles):
    return _column_kernel(
        "tile_columns_writer.cpp",
        grid,
        where,
        ttnn.WriterConfigDescriptor(),
        [tiles] + accessor_args(out),
        [out],
    )


def _reduce_columns(inputs, shape, count, reader, reader_args, *, scale=None):
    mesh = inputs[0].device()
    tiles = (shape[-1] // 32) * -(-shape[-2] // 32)
    grid, where = _worker_grid(mesh)
    out = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    kernels = [
        _column_kernel(
            reader,
            grid,
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_args + accessor_args(*inputs),
            inputs,
        ),
        _column_kernel(
            "tile_columns_compute.cpp",
            grid,
            where,
            compute_config(ttnn.MathFidelity.HiFi3),
            [count, tiles] if scale is None else [count, tiles, f32_bits(scale)],
            defines=[("QWEN_GDN_SILU", "1")] if scale is None else [],
        ),
        _writer(out, grid, where, tiles),
    ]
    buffers = [cb(i, count, ttnn.bfloat16, where) for i in range(2)]
    buffers.append(cb(16, 1, ttnn.bfloat16, where))
    ttnn.generic_op(
        [*inputs, out],
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers),
    )
    return out
