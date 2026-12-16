"""Host side of the partial exchange between the two chips (see kernels/exchange.hpp)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import ttnn

from tt_models.common.ops.program import cb, core_set, kernel

if TYPE_CHECKING:
    from tt_models.common.ops.placement import Placement

MAX_TOKENS = 32  # tile rows
DIRECT_ROWS = (
    16  # from this many rows on, the partials go straight from worker to worker
)
PACKET = 4096  # payload bytes per fabric packet
CB_PART, CB_REMOTE, CB_TX, CB_RX = 10, 11, 12, 13
SEM_GATHER, SEM_REMOTE = 6, 7


class Exchange:
    """Adds the exchange buffers, semaphores and gateway kernels to a program of `place`."""

    def __init__(
        self,
        place: Placement,
        workers: int,
        cols: int,
        rows: int,
        cores: list[list[ttnn.CoreCoord]] | None = None,
    ):
        """cores: the workers of each chip, by default its first ones that stream from DRAM."""
        self.fabric = place.require_fabric()
        self.cores = cores or [
            [c for _, _, c in chip[:workers]] for chip, _ in place.chips
        ]
        assert rows <= MAX_TOKENS
        self.place = place
        self.workers = workers
        self.cols = cols
        self.rows = rows
        self.worker_bytes = rows * cols * 32 * 4
        self.bytes = workers * self.worker_bytes
        self.direct = rows >= DIRECT_ROWS

    def defines(self) -> list[tuple[str, str]]:
        """For the kernels of the workers."""
        packets = -(-self.worker_bytes // PACKET)
        return [("EXCHANGE_DIRECT", str(packets))] if self.direct else []

    def buffers(self) -> list[ttnn.CBDescriptor]:
        e = self.place.everywhere
        buffers = [
            cb(CB_PART, self.cols, ttnn.float32, e, rows=self.rows),
            cb(CB_REMOTE, self.cols, ttnn.float32, e, rows=self.rows),
            cb(CB_TX, 1, ttnn.uint32, e, 2 * PACKET if self.direct else self.bytes),
        ]
        if not self.direct:
            buffers.append(cb(CB_RX, 1, ttnn.uint32, e, self.bytes))
        return buffers

    def semaphores(self) -> list[ttnn.SemaphoreDescriptor]:
        return self.place.semaphores(SEM_GATHER, SEM_REMOTE)

    def gateway_args(self, chip: int) -> list[int]:
        gate = self.place.noc(self.place.gateways[chip])
        return [gate.x, gate.y]

    def kernels(
        self, program: ttnn.ProgramDescriptor, chip: int
    ) -> list[ttnn.KernelDescriptor]:
        """Gateway kernels of `chip`; also registers its fabric connection with `program`."""
        place = self.place
        if self.direct:
            return [
                direct_gateway(
                    place,
                    program,
                    chip,
                    self.cores,
                    self.worker_bytes,
                    CB_PART,
                    CB_REMOTE,
                )
            ]
        fabric = self.fabric
        gate = place.gateways[chip]
        peer = place.noc(place.gateways[1 - chip])
        where = core_set([gate])
        ready = ttnn.get_global_semaphore_address(fabric.ready)
        count = ttnn.get_global_semaphore_address(fabric.count)
        workers = [place.noc(c) for c in self.cores[chip]]
        ct = [self.workers, self.bytes, PACKET]
        link = fabric.connect(program, chip, gate)
        return [
            kernel(
                "gateway_tx.cpp",
                where,
                ttnn.WriterConfigDescriptor(),
                ct,
                {gate: [ready, count, peer.x, peer.y] + list(link)},
            ),
            kernel(
                "gateway_rx.cpp",
                where,
                ttnn.ReaderConfigDescriptor(),
                ct,
                {gate: [count] + [v for c in workers for v in (c.x, c.y)]},
            ),
        ]


def direct_gateway(
    place: Placement,
    program: ttnn.ProgramDescriptor,
    chip: int,
    cores: list[list[ttnn.CoreCoord]],
    worker_bytes: int,
    src_cb: int,
    dst_cb: int,
) -> ttnn.KernelDescriptor:
    """Connect matching workers on both chips and send each worker's src_cb to its peer's dst_cb."""
    fabric = place.require_fabric()
    gate = place.gateways[chip]
    link = fabric.connect(program, chip, gate)
    peer = place.noc(place.gateways[1 - chip])
    ready = ttnn.get_global_semaphore_address(fabric.ready)
    local, remote = cores[chip], cores[1 - chip]
    coords = [place.noc(c) for c in local + remote]
    args = [ready, peer.x << 16 | peer.y] + [c.x << 16 | c.y for c in coords]
    return kernel(
        "gateway_direct.cpp",
        core_set([gate]),
        ttnn.WriterConfigDescriptor(),
        [len(local), len(local) * worker_bytes, PACKET, src_cb, dst_cb],
        {gate: args + list(link)},
    )
