"""Inkling 2 Mini expert activation for Wormhole BF16 tensors."""

import math

import ttnn

from tt_models.common.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    kernel,
)


def softcapped_swiglu(gate: ttnn.Tensor, up: ttnn.Tensor) -> ttnn.Tensor:
    """Apply the model's softcapped SwiGLU to matching interleaved tiles."""
    dtype = ttnn.bfloat16
    tile = ttnn.TILE_LAYOUT
    mesh = gate.device()
    if gate.shape != up.shape or mesh != up.device():
        raise ValueError("gate and up must have the same shape and mesh")
    for x in (gate, up):
        if x.dtype != dtype or x.layout != tile or x.memory_config().is_sharded():
            raise ValueError("expected interleaved BF16 tiles")
    pages = math.prod(gate.padded_shape) // 1024
    cores = grid_cores(mesh, pages)
    where = core_set(cores)
    out = ttnn.allocate_tensor_on_device(
        gate.shape, dtype, tile, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    count, extra = divmod(pages, len(cores))
    jobs = {
        core: (i * count + min(i, extra), count + int(i < extra))
        for i, core in enumerate(cores)
    }
    layout = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "inkling_swiglu_io.cpp",
                where,
                ttnn.ReaderConfigDescriptor(),
                accessor_args(gate, up),
                {
                    c: [gate.buffer_address(), up.buffer_address(), *job]
                    for c, job in jobs.items()
                },
                [("READER", "1")],
            ),
            kernel(
                "inkling_swiglu_io.cpp",
                where,
                ttnn.WriterConfigDescriptor(),
                accessor_args(out),
                {c: [out.buffer_address(), *job] for c, job in jobs.items()},
            ),
            kernel(
                "inkling_swiglu_compute.cpp",
                where,
                compute_config(ttnn.MathFidelity.HiFi3, full_sync=True),
                rt={c: [n] for c, (_, n) in jobs.items()},
            ),
        ],
        semaphores=[],
        cbs=[cb(i, 2, dtype, where) for i in (0, 1, 16)],
    )
    ttnn.generic_op([gate, up, out], layout)
    return out
