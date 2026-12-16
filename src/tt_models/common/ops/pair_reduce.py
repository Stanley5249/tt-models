"""All-reduce (sum) of a tile tensor between the two chips of an N300.

Each chip sends its partial tensor straight to the other one and adds what it
receives. One sender core streams the pages over the Ethernet link into the buffers
of `ADDERS` cores on the other chip; these add the local pages and write the result.

Unlike the ttnn collectives, the program allocates nothing that outlives it: its
flags are the global semaphores of the placement, which exist before any trace. A
prefill length that first appears while serving therefore cannot put a semaphore
into memory that a decode trace reuses.

A sender first tells its counterpart that this chip runs the program, and waits for
the same signal, so no data lands before the receiving buffers belong to this
program.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ttnn

from tt_models.common.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
)

if TYPE_CHECKING:
    from tt_models.common.ops.placement import Fabric, Placement

ADDERS = 8
PACKET_TILES = {ttnn.bfloat16: 2, ttnn.bfloat8_b: 4}  # tiles that fit one fabric packet
RECEIVED = (
    128 * 1024
)  # bytes per adder and program; larger tensors take several programs


def pair_reduce(place: Placement, x: ttnn.Tensor) -> ttnn.Tensor:
    """x [1, 1, T, N] TILE interleaved, its tile count a multiple of 8 -> sum over both chips as
    bf16 in DRAM; `x` is freed. A bfp8 tensor takes half as long as a bf16 one."""
    fabric = place.require_fabric()
    out = ttnn.allocate_tensor_on_device(
        x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, place.mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    pages = x.padded_shape[2] // 32 * (x.padded_shape[3] // 32)
    assert pages % ADDERS == 0, pages
    most = ADDERS * (RECEIVED // 2048 * PACKET_TILES[x.dtype] // 2)
    for first in range(0, pages, most):
        count = min(pages - first, most)
        program = ttnn.MeshProgramDescriptor()
        for chip in range(2):
            at = ttnn.MeshCoordinate(0, chip)
            program[ttnn.MeshCoordinateRange(at, at)] = _program(
                place, fabric, x, out, chip, first, count
            )
        ttnn.generic_op([x, out], program)
    x.deallocate(True)
    return out


def _program(
    place: Placement,
    fabric: Fabric,
    x: ttnn.Tensor,
    out: ttnn.Tensor,
    chip: int,
    first: int,
    pages: int,
) -> ttnn.ProgramDescriptor:
    n = pages // ADDERS  # pages per adder
    sender = ttnn.CoreCoord(0, 0)
    adders = [
        ttnn.CoreCoord(i % place.grid.x, 1 + i // place.grid.x) for i in range(ADDERS)
    ]
    ready = ttnn.get_global_semaphore_address(fabric.ready)
    count = ttnn.get_global_semaphore_address(fabric.count)
    send_set, add_set = core_set([sender]), core_set(adders)
    both = core_set([sender] + adders)
    dtype, per = x.dtype, PACKET_TILES[x.dtype]
    packets = -(-n // per)
    depth = min(packets * per, 16)  # tiles of every circular buffer that only streams
    cbs = [
        cb(0, 4 * ADDERS * per, dtype, both),  # sender: pages on their way out
        cb(1, depth, dtype, both),  # adder: local pages
        cb(2, packets * per, dtype, both),  # adder: received pages
        cb(16, depth, ttnn.bfloat16, both),
    ]
    program = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=cbs)
    peer = place.noc(sender)
    coords = [v for a in adders for v in (place.noc(a).x, place.noc(a).y)]
    link = fabric.connect(program, chip, sender)
    common = [n, per, packets, ADDERS, TILE_BYTES[dtype]]
    program.kernels = [
        kernel(
            "pair_send_reader.cpp",
            send_set,
            ttnn.ReaderConfigDescriptor(),
            common + accessor_args(x),
            {sender: [x.buffer_address(), first]},
        ),
        kernel(
            "pair_send_writer.cpp",
            send_set,
            ttnn.WriterConfigDescriptor(),
            common,
            {sender: [ready, count, peer.x, peer.y] + coords + list(link)},
        ),
        kernel(
            "pair_add_reader.cpp",
            add_set,
            ttnn.ReaderConfigDescriptor(),
            common + accessor_args(x),
            {
                c: [x.buffer_address(), first + a * n, count]
                for a, c in enumerate(adders)
            },
        ),
        kernel(
            "pair_add_writer.cpp",
            add_set,
            ttnn.WriterConfigDescriptor(),
            common + accessor_args(out),
            {c: [out.buffer_address(), first + a * n] for a, c in enumerate(adders)},
        ),
        kernel(
            "pair_add_compute.cpp",
            add_set,
            compute_config(ttnn.MathFidelity.HiFi2),
            [],
            {c: [n] for c in adders},
        ),
    ]
    return program
