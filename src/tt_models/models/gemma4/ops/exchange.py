"""Host side of the partial exchange between the two chips (see kernels/exchange.hpp)."""

import ttnn

from tt_models.models.gemma4.ops.program import cb, core_set, kernel

MAX_TOKENS = 32  # tile rows
DIRECT_ROWS = (
    16  # from this many rows on, the partials go straight from worker to worker
)
PACKET = 4096  # payload bytes per fabric packet
CB_PART, CB_REMOTE, CB_TX, CB_RX = 10, 11, 12, 13
SEM_GATHER, SEM_REMOTE = 6, 7


class Exchange:
    """Adds the exchange buffers, semaphores and gateway kernels to a program of `place`."""

    def __init__(self, place, workers: int, cols: int, rows: int):
        assert place.mesh.get_num_devices() == 2
        assert rows <= MAX_TOKENS
        self.place = place
        self.workers = workers
        self.cols = cols
        self.rows = rows
        self.bytes = workers * rows * cols * 32 * 4
        self.direct = rows >= DIRECT_ROWS

    def defines(self) -> list:
        """For the kernels of the workers."""
        packets = -(-self.bytes // self.workers // PACKET)
        return [("EXCHANGE_DIRECT", str(packets))] if self.direct else []

    def buffers(self) -> list:
        e = self.place.everywhere
        if self.direct:
            return [
                cb(CB_PART, self.cols, ttnn.float32, e, rows=self.rows),
                cb(CB_REMOTE, self.cols, ttnn.float32, e, rows=self.rows),
                cb(CB_TX, 1, ttnn.uint32, e, 2 * PACKET),
            ]
        return [
            cb(CB_PART, self.cols, ttnn.float32, e, rows=self.rows),
            cb(CB_REMOTE, self.cols, ttnn.float32, e, rows=self.rows),
            cb(CB_TX, 1, ttnn.uint32, e, self.bytes),
            cb(CB_RX, 1, ttnn.uint32, e, self.bytes),
        ]

    def semaphores(self) -> list:
        return [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, self.place.everywhere, 0)
            for i in (SEM_GATHER, SEM_REMOTE)
        ]

    def gateway_args(self, chip: int) -> list[int]:
        gate = self.place.noc(self.place.gateways[chip])
        return [gate.x, gate.y]

    def kernels(self, program, chip: int) -> list:
        """Gateway kernels of `chip`; also registers its fabric connection with `program`."""
        place = self.place
        gate = place.gateways[chip]
        peer = place.noc(place.gateways[1 - chip])
        where = core_set([gate])
        ready = ttnn.get_global_semaphore_address(place.ready)
        count = ttnn.get_global_semaphore_address(place.count)
        workers = [place.noc(c) for _, _, c in place.chips[chip][0][: self.workers]]
        ct = [self.workers, self.bytes, PACKET]
        # The second Ethernet link carries the dispatch traffic of the remote chip.
        link = ttnn.setup_fabric_connection(
            mesh_device=place.mesh,
            src_fabric_node_id=place.nodes[chip],
            dst_fabric_node_id=place.nodes[1 - chip],
            link_idx=0,
            program_descriptor=program,
            worker_core=gate,
        )
        if self.direct:
            cores = [c for _, _, c in place.chips[chip][0][: self.workers]]
            others = [c for _, _, c in place.chips[1 - chip][0][: self.workers]]
            return [
                direct_gateway(
                    place, link, chip, cores, others, self.bytes, CB_PART, CB_REMOTE
                )
            ]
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


def direct_gateway(place, link, chip, cores, others, size, src_cb, dst_cb):
    """Gateway kernel that sends the start of buffer `src_cb` of every core to the start of buffer
    `dst_cb` of the counterpart in `others` on the other chip, `size` bytes of all cores together.
    `link`: the fabric connection that the program set up for the gateway."""
    gate = place.gateways[chip]
    peer = place.noc(place.gateways[1 - chip])
    ready = ttnn.get_global_semaphore_address(place.ready)
    coords = [place.noc(c) for c in cores] + [
        place.mesh.worker_core_from_logical_core(c) for c in others
    ]
    args = [ready, peer.x << 16 | peer.y] + [c.x << 16 | c.y for c in coords]
    return kernel(
        "gateway_direct.cpp",
        core_set([gate]),
        ttnn.WriterConfigDescriptor(),
        [len(cores), size, PACKET, src_cb, dst_cb],
        {gate: args + list(link)},
    )
