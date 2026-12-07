"""Output gate of the Qwen4 attention: x * sigmoid(g) over `row_tiles` tensors, one program."""

from pathlib import Path

import ttnn

from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
    tile_rows,
)

KERNELS = Path(__file__).with_name("kernels")
PER_CORE = 2  # column tiles per core


def gate(place: Placement, x: ttnn.Tensor, g: ttnn.Tensor, first: int) -> ttnn.Tensor:
    """x: `row_tiles` [N]; g: `row_tiles` whose tiles first .. first + N - 1 are the gate.

    Returns x * sigmoid(g) as `row_tiles` [N] on the hub.
    """
    rows = tile_rows(x)
    n = x.shape[2]
    out = place.row_tiles(n, rows)
    cores = place.cores(-(-n // PER_CORE))
    where = core_set(cores)
    bf16 = ttnn.bfloat16
    cbs = [cb(i, PER_CORE, bf16, where, rows=rows) for i in range(3)]
    defines = [("TILE_H", str(rows))]
    reader_rt, writer_rt, compute_rt = {}, {}, {}
    for i, core in enumerate(cores):
        count = min(PER_CORE, n - i * PER_CORE)
        reader_rt[core] = [x.buffer_address(), g.buffer_address(), i * PER_CORE, count]
        writer_rt[core] = [out.buffer_address(), i * PER_CORE, count]
        compute_rt[core] = [count]
    kernels = [
        kernel(
            str(KERNELS / "gate_reader.cpp"),
            where,
            ttnn.ReaderConfigDescriptor(),
            [first] + accessor_args(x, g),
            reader_rt,
            defines,
        ),
        kernel(
            str(KERNELS / "gate_writer.cpp"),
            where,
            ttnn.WriterConfigDescriptor(),
            accessor_args(out),
            writer_rt,
            defines,
        ),
        kernel(
            str(KERNELS / "gate_compute.cpp"),
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
            [],
            compute_rt,
            defines,
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([x, g, out], program)
    return out
