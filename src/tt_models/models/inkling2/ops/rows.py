"""Conversions between the tensors of TTNN ops and those of the decode programs."""

import torch
import ttnn

from tt_models.common.ops.placement import Placement
from tt_models.common.ops.program import accessor_args, cb, core_set
from tt_models.models.inkling2.ops import kernel

TILE = 32


def pack_rows(x: torch.Tensor) -> torch.Tensor:
    """[R, W] as the pages of a `row_tiles` tensor [1, 1, W / 32, 32 R]."""
    rows = len(x)
    return x.view(rows, -1, 2, 16).permute(1, 2, 0, 3).reshape(1, 1, -1, TILE * rows)


def unpack_rows(x: torch.Tensor) -> torch.Tensor:
    """The inverse of `pack_rows`."""
    cols, rows = x.shape[-2], x.shape[-1] // TILE
    return x.view(cols, 2, rows, 16).permute(2, 0, 1, 3).reshape(rows, cols * TILE)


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


def to_rows(
    place: Placement, x: ttnn.Tensor, rows: int, *, lower: bool = False
) -> ttnn.Tensor:
    """The first rows of x [1, 1, 32, W] TILE as `Placement.row_tiles`, or those from row 16 on."""
    cols = x.shape[3] // TILE
    out = place.row_tiles(cols, rows)
    return _run(
        "rows.cpp", place, [rows, cols, 1, int(lower)], [x, out], cols * rows * 64
    )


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
    return _run("rows.cpp", place, [rows, cols, 0, 0], [x, out], cols * rows * 64)
