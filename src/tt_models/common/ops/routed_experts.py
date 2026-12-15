"""Prefill experts with compacted tokens.

Every expert only computes the tokens that selected it. A job is one expert with up
to 64 of its tokens; a core gathers these input rows, streams the expert's weights,
and scatters the output rows into a staging tensor with one layer per selected
expert of a token. The layers are then added. The weights are the units and blocks
of `FeedForwardOp`, so decode and prefill share them.
"""

import ttnn

from tt_models.common.ops.feed_forward import DOWN_COLS, FeedForwardOp
from tt_models.common.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    kernel,
    reader_config,
    writer_config,
)

JOB_TOKENS = 64


def routed_experts(
    op: FeedForwardOp,
    x: ttnn.Tensor,
    routes: ttnn.Tensor,
    gate_up: ttnn.Tensor,
    down: ttnn.Tensor,
    top_k: int,
    staging: ttnn.Tensor | None = None,
    *,
    inkling_swiglu: bool = False,
):
    """x [1, 1, T, H] bf16 TILE (T a multiple of 32), routes from `route` of the
    same tokens. staging: a row-major bf16 buffer of at least top_k * T rows
    of H for the experts' outputs, kept by the caller; by default one of this call.

    Returns this chip's partial expert output [1, 1, T, H] bf16 TILE.
    """
    tokens, hidden = x.shape[2], x.shape[3]
    memory = ttnn.DRAM_MEMORY_CONFIG  # the circular buffers need most of L1

    def rows(n: int):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n, hidden]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            op.place.mesh,
            memory,
        )

    x_rm = ttnn.untilize(x, memory_config=memory)
    owned = staging is None
    if owned:
        staging = rows(top_k * tokens)
    assert staging.shape[2] >= top_k * tokens
    total = rows(tokens)
    program = _jobs_program(
        op, x_rm, routes, gate_up, down, staging, top_k, inkling_swiglu
    )
    ttnn.generic_op([x_rm, routes, gate_up, down, staging], program)
    x_rm.deallocate(True)
    ttnn.generic_op([staging, total], _sum_program(staging, total, top_k))
    if owned:
        staging.deallocate(True)
    out = ttnn.tilize(total, memory_config=memory)
    total.deallocate(True)
    return out


def _jobs_program(
    op: FeedForwardOp,
    x: ttnn.Tensor,
    routes: ttnn.Tensor,
    gate_up: ttnn.Tensor,
    down: ttnn.Tensor,
    staging: ttnn.Tensor,
    top_k: int,
    inkling_swiglu: bool,
):
    mesh, tokens = op.place.mesh, x.shape[2]
    cores = grid_cores(mesh)
    where = core_set(cores)
    bf16 = ttnn.bfloat16
    jobs = op.experts + tokens * top_k // JOB_TOKENS + 1
    jobs_bytes = (
        tokens * top_k * 4 + 4 * op.experts + 64 + 8 * jobs + tokens * top_k * 4
    )
    cbs = [
        cb(0, 2 * op.h_t, bf16, where),
        cb(1, 2 * op.gu_tiles, op.dtype, where),
        cb(2, 2, bf16, where),
        cb(3, 2, ttnn.uint32, where, 32),
        cb(4, 2 * op.i_t, bf16, where),
        cb(5, 2 * op.d_tiles, op.dtype, where),
        cb(6, 1, ttnn.uint32, where, (jobs_bytes + 63) // 64 * 64),
        cb(7, op.h_t, bf16, where),
        cb(8, 2, ttnn.uint32, where, 32),
        cb(16, 2 * op.h_t, bf16, where),
    ]
    common = [
        op.h_t,
        op.i_t,
        op.experts,
        DOWN_COLS,
        op.down_stride,
        op.place.banks,
        TILE_BYTES[op.dtype],
        tokens,
        top_k,
    ]
    addr = [t.buffer_address() for t in (routes, gate_up, down)]
    home = op.place.noc(cores[0])
    counter = [home.x, home.y]  # the core that holds the job counter
    sems = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, where, 0)]
    kernels: list[ttnn.KernelDescriptor] = []
    for noc in (0, 1):  # half of the cores read the weights over each NoC
        some = [c for c in cores if (c.x + c.y) % 2 == noc]
        kernels += [
            kernel(
                "routed_reader.cpp",
                core_set(some),
                reader_config(noc),
                common + accessor_args(routes),
                dict.fromkeys(some, addr + counter),
            ),
            kernel(
                "routed_writer.cpp",
                core_set(some),
                writer_config(1 - noc),
                common + accessor_args(x, staging),
                {c: [x.buffer_address(), staging.buffer_address()] for c in some},
            ),
        ]
    activation = "INKLING_SWIGLU" if inkling_swiglu else "USE_SILU" if op.silu else None
    kernels += [
        kernel(
            "routed_compute.cpp",
            where,
            compute_config(op.fidelity, full_sync=True),
            common,
            None,
            [("MM_FIDELITY", f"MathFidelity::{op.fidelity.name}")]
            + ([(activation, "1")] if activation else []),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


def _sum_program(staging: ttnn.Tensor, out: ttnn.Tensor, layers: int):
    mesh, tokens, row = out.device(), out.shape[2], out.shape[3] * 2
    step = next(n for n in (1, 2, 4, 8) if n * row % 2048 == 0)  # whole raw tiles
    tiles = step * row // 2048
    cores = grid_cores(mesh)
    steps = tokens // step
    n = min(len(cores), steps)
    cores = cores[:n]
    where = core_set(cores)
    per = [steps // n + (1 if i < steps % n else 0) for i in range(n)]
    first = [step * sum(per[:i]) for i in range(n)]
    cbs = [
        cb(0, (layers + 1) // 2 * 2 * tiles, ttnn.bfloat16, where),
        cb(16, 2 * tiles, ttnn.bfloat16, where),
    ]
    kernels = [
        kernel(
            "layer_sum_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [layers, tokens, row, step] + accessor_args(staging),
            {
                c: [staging.buffer_address(), first[i], step * per[i]]
                for i, c in enumerate(cores)
            },
        ),
        kernel(
            "layer_sum_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            [row, step] + accessor_args(out),
            {
                c: [out.buffer_address(), first[i], step * per[i]]
                for i, c in enumerate(cores)
            },
        ),
        kernel(
            "layer_sum_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi2),
            [layers, tiles],
            {c: [per[i]] for i, c in enumerate(cores)},
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
