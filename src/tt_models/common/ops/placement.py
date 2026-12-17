"""Core placement shared by the programs that stream weights from DRAM.

Weights are stored as tile-row shards dealt round-robin over the DRAM banks.
`per_bank` worker cores sit next to each bank and stream its shards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ttnn

from tt_models.common.ops.program import (
    RuntimeArgs,
    core_set,
    grid_cores,
    kernel,
    reader_config,
    row_tiles,
    writer_config,
)
from tt_models.common.ops.routes import Sources, choose_streams, spread_streams

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

TILE = 32
HUB_ROWS = 4
PREFETCH_COLS = 2


type Coord = tuple[int, int]
type Workers = list[tuple[int, int, ttnn.CoreCoord]]


def physical_coords(mesh: ttnn.MeshDevice) -> list[dict[Coord, Coord]]:
    """Per chip, {(logical x, y): physical NoC 0 (x, y)} of the worker cores.

    Chips have different rows harvested, so a logical row is at a different physical row on each of them.
    """
    g = mesh.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))]
    )
    spec = ttnn.ShardSpec(cores, [1, 8], ttnn.ShardOrientation.ROW_MAJOR)
    memory = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec
    )
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, g.x * g.y, 8]),
        ttnn.uint32,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh,
        memory,
    )
    args = {c: [out.buffer_address()] for c in grid_cores(mesh)}
    probe = kernel("probe_coords.cpp", cores, ttnn.ReaderConfigDescriptor(), rt=args)
    program = ttnn.ProgramDescriptor(kernels=[probe], semaphores=[], cbs=[])
    ttnn.generic_op([out, out], program)
    host = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    out.deallocate(True)
    return [
        {
            (i % g.x, i // g.x): (int(row[0]), int(row[1]))
            for i, row in enumerate(chip.reshape(-1, 8))
        }
        for chip in host
    ]


class Fabric:
    """Keep both gateway semaphores alive across programs so early signals survive."""

    def __init__(self, mesh: ttnn.MeshDevice, cores: ttnn.CoreRangeSet):
        self.mesh = mesh
        self.ready = ttnn.create_global_semaphore(mesh, cores, 0)
        self.count = ttnn.create_global_semaphore(mesh, cores, 0)
        self._nodes = [
            mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, c)) for c in range(2)
        ]

    def connect(
        self, program: ttnn.ProgramDescriptor, chip: int, core: ttnn.CoreCoord
    ) -> list[int]:
        # The second Ethernet link carries the remote chip's dispatch traffic.
        return ttnn.setup_fabric_connection(
            mesh_device=self.mesh,
            src_fabric_node_id=self._nodes[chip],
            dst_fabric_node_id=self._nodes[1 - chip],
            link_idx=0,
            program_descriptor=program,
            worker_core=core,
        )


class Placement:
    """Workers and hub of every chip of a mesh.

    Worker q = w * banks + bank, so a shard index s with s % stride == q is in bank q % banks.
    """

    def __init__(self, mesh: ttnn.MeshDevice, per_bank: int = 2):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        # The last columns belong to the prefetcher.
        self.grid = ttnn.CoreCoord(g.x - PREFETCH_COLS, g.y)
        self.per_bank = per_bank
        self.banks = mesh.dram_grid_size().x
        self.stride = self.banks * per_bank
        banks = [
            mesh.dram_core_from_logical_core(ttnn.CoreCoord(b, 0))
            for b in range(self.banks)
        ]
        banks = [(c.x, c.y) for c in banks]
        self.bank_coords = banks
        self.hub = ttnn.CoreCoord(self.grid.x // 2, self.grid.y // 2)
        decode = [(x, y) for y in range(g.y) for x in range(self.grid.x)]
        spare = [(x, y) for y in range(g.y) for x in range(self.grid.x, g.x)]
        workers = [c for c in decode if c != (self.hub.x, self.hub.y)]
        self.coords = physical_coords(mesh)
        self.streams = [
            choose_streams(banks, coords, workers, spare) for coords in self.coords
        ]
        # Per chip the workers as (bank, w, core): worker q = w * banks + bank.
        self.chips = [
            (
                [
                    (b, w, ttnn.CoreCoord(*s.workers[b][w]))
                    for w in range(per_bank)
                    for b in range(self.banks)
                ],
                self.hub,
            )
            for s in self.streams
        ]
        # The other decode cores: a gateway to the other chip, and idle ones.
        self.gateways: list[ttnn.CoreCoord] = []
        self.idle: list[list[ttnn.CoreCoord]] = []
        for chip, _ in self.chips:
            used = {(c.x, c.y) for _, _, c in chip}
            gate, *idle = [ttnn.CoreCoord(*c) for c in workers if c not in used]
            self.gateways.append(gate)
            self.idle.append(idle)
        self.prefetch_cores = [
            [ttnn.CoreCoord(*c) for c in s.prefetch] for s in self.streams
        ]
        self.everywhere = self._columns(0, self.grid.x)
        self.spare = self._columns(self.grid.x, g.x)
        self.is_split = False
        self.manager = mesh.create_sub_device_manager(
            [ttnn.SubDevice([self.everywhere]), ttnn.SubDevice([self.spare])], 0
        )
        self._fabric = (
            Fabric(mesh, self.everywhere) if mesh.get_num_devices() == 2 else None
        )

    def __reduce__(self) -> tuple[type[Placement], tuple[ttnn.MeshDevice, int]]:
        """Build it again on the mesh of another process. Its sub-devices and semaphores belong to this one."""
        return Placement, (self.mesh, self.per_bank)

    def spread(
        self, chip: int, streams: list[list[tuple[int, float]]]
    ) -> list[tuple[ttnn.CoreCoord, int]]:
        """A core and a NoC for every stream, which is a list of (bank, load). Uses no hub or gateway."""
        sources: tuple[Sources, ...] = tuple(
            tuple((self.bank_coords[bank], load) for bank, load in stream)
            for stream in streams
        )
        pool = [c for _, _, c in self.chips[chip][0]] + self.idle[chip]
        found = spread_streams(
            sources,
            tuple(sorted(self.coords[chip].items())),
            tuple((c.x, c.y) for c in pool),
            self.stride,
        )
        return [(ttnn.CoreCoord(*core), noc) for core, noc in found]

    def require_fabric(self) -> Fabric:
        if self._fabric is None:
            raise ValueError("This operation requires exactly two chips")
        return self._fabric

    def _columns(self, x0: int, x1: int) -> ttnn.CoreRangeSet:
        return ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(
                    ttnn.CoreCoord(x0, 0), ttnn.CoreCoord(x1 - 1, self.grid.y - 1)
                )
            ]
        )

    def split_grid(self, split: bool) -> None:
        """Whether programs of the decode and of the spare columns may run at the same time.
        While the grid is split, no program may use cores of both."""
        if split == self.is_split:
            return
        if split:
            self.mesh.load_sub_device_manager(self.manager)
            # Host transfers wait for the decode cores only; the prefetcher waits for them itself.
            self.mesh.set_sub_device_stall_group([ttnn.SubDeviceId(0)])
        else:
            self.mesh.clear_loaded_sub_device_manager()
        self.is_split = split

    def noc(self, core: ttnn.CoreCoord) -> ttnn.CoreCoord:
        return self.mesh.worker_core_from_logical_core(core)

    def cores(self, n: int) -> list[ttnn.CoreCoord]:
        """The first `n` decode cores in row-major order."""
        grid = self.grid
        return [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n)]

    def unused(self, used: list[ttnn.CoreCoord]) -> list[ttnn.CoreCoord]:
        """The other cores of the chip, those outside of the decode columns first."""
        own = {(c.x, c.y) for c in [*used, self.hub]}
        g = self.mesh.compute_with_storage_grid_size()
        spare = [(x, y) for y in range(g.y) for x in range(self.grid.x, g.x)]
        decode = [(x, y) for y in range(g.y) for x in range(self.grid.x)]
        return [ttnn.CoreCoord(*c) for c in spare + decode if c not in own]

    def semaphores(self, *ids: int) -> list[ttnn.SemaphoreDescriptor]:
        return [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, self.everywhere, 0)
            for i in ids
        ]

    def mcast_args(self) -> list[int]:
        """Rectangle of a NoC 1 multicast to the whole grid (far corner first) and its destinations."""
        near = self.noc(ttnn.CoreCoord(0, 0))
        far = self.noc(ttnn.CoreCoord(self.grid.x - 1, self.grid.y - 1))
        return [far.x, far.y, near.x, near.y, self.grid.x * self.grid.y - 1]

    def stream_kernels(
        self,
        workers: Workers,
        reader: str,
        writer: str,
        reader_ct: Sequence[int],
        writer_ct: Sequence[int],
        rt_r: RuntimeArgs,
        rt_w: RuntimeArgs,
        defines: Sequence[tuple[str, str]] = (),
        nocs: Sequence[int] | None = None,
    ) -> list[ttnn.KernelDescriptor]:
        """Reader and writer kernels of the workers: worker w of a bank reads weights over NoC w % 2, or over
        its entry in `nocs`, and does everything else over the other NoC."""
        over = nocs or [w % 2 for _, w, _ in workers]
        out: list[ttnn.KernelDescriptor] = []
        for noc in (0, 1):
            cores = [c for (_, _, c), n in zip(workers, over, strict=False) if n == noc]
            if cores:
                where = core_set(cores)
                out += [
                    kernel(
                        reader,
                        where,
                        reader_config(noc),
                        reader_ct,
                        {c: rt_r[c] for c in cores},
                        defines,
                    ),
                    kernel(
                        writer,
                        where,
                        writer_config(1 - noc),
                        writer_ct,
                        {c: rt_w[c] for c in cores},
                        defines,
                    ),
                ]
        return out

    def row_tiles(self, cols: int, rows: int) -> ttnn.Tensor:
        """Like `program.row_tiles`, but all in the L1 of the hub, so that the program that takes the
        tensor as its input multicasts it at once. High tensors, which would be too large, are spread
        over the grid."""
        memory = ttnn.L1_MEMORY_CONFIG
        if rows <= HUB_ROWS:
            spec = ttnn.ShardSpec(
                core_set([self.hub]), [cols, 32 * rows], ttnn.ShardOrientation.ROW_MAJOR
            )
            memory = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec
            )
        return row_tiles(self.mesh, cols, rows, memory_config=memory)

    def run(
        self,
        io: list[ttnn.Tensor],
        build: Callable[[int, Workers, ttnn.CoreCoord], ttnn.ProgramDescriptor],
    ):
        """Run `build(chip, workers, hub)` -> ProgramDescriptor on every chip."""
        program = ttnn.MeshProgramDescriptor()
        for i, (workers, hub) in enumerate(self.chips):
            at = ttnn.MeshCoordinate(0, i)
            program[ttnn.MeshCoordinateRange(at, at)] = build(i, workers, hub)
        return ttnn.generic_op(io, program)

    def shard_memory_config(self, shard_tiles: int) -> ttnn.MemoryConfig:
        """DRAM, one tile row of `shard_tiles` tiles per shard, shards round-robin over the banks."""
        grid = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.banks - 1, 0))]
        )
        return ttnn.MemoryConfig(
            buffer_type=ttnn.BufferType.DRAM,
            nd_shard_spec=ttnn.NdShardSpec(
                ttnn.Shape([TILE, shard_tiles * TILE]),
                grid,
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
