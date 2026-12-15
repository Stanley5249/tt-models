"""Conversions between the tensors of TTNN ops and those of the decode programs."""

import ttnn

from tt_models.common.ops.placement import Placement
from tt_models.common.ops.program import accessor_args, cb, core_set
from tt_models.models.inkling2.ops import kernel
from tt_models.models.inkling2.ops.attend import RECORD

TILE = 32


def _run(
    name: str,
    place: Placement,
    ct: list[int],
    io: list[ttnn.Tensor],
    scratch: int,
) -> ttnn.Tensor:
    """Run a data movement kernel on the hub core. The last tensor of `io` is the output."""
    where = core_set([place.hub])
    args = {place.hub: [t.buffer_address() for t in io]}
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                name,
                where,
                ttnn.ReaderConfigDescriptor(),
                [*ct, *accessor_args(*io)],
                args,
            )
        ],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, where, -(-scratch // 32) * 32)],
    )
    return ttnn.generic_op(io, program)


def to_rows(place: Placement, x: ttnn.Tensor, rows: int) -> ttnn.Tensor:
    """The first rows of x [1, 1, 32, W] TILE as `Placement.row_tiles`."""
    cols = x.shape[3] // TILE
    out = place.row_tiles(cols, rows)
    return _run("rows.cpp", place, [rows, cols, 1], [x, out], cols * rows * 64)


def from_rows(place: Placement, x: ttnn.Tensor) -> ttnn.Tensor:
    """`row_tiles` as [1, 1, 32, W] TILE. Rows beyond the users are undefined."""
    cols, rows = x.shape[2], x.shape[3] // TILE
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, TILE, cols * TILE]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        place.mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    return _run("rows.cpp", place, [rows, cols, 0], [x, out], cols * rows * 64)


def spread(
    place: Placement, routes: ttnn.Tensor, parts: ttnn.Tensor, experts: int, top_k: int
) -> ttnn.Tensor:
    """The dense routing [1, 1, users, experts] of a decode step from the compact routes of `route`."""
    users = parts.shape[3] // RECORD
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, users, experts]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        place.mesh,
        ttnn.L1_MEMORY_CONFIG,
    )
    scratch = TILE * 4 * top_k + users * (4 * RECORD + 2 * experts)
    ct = [users, experts, top_k]
    return _run("spread.cpp", place, ct, [routes, parts, out], scratch)
