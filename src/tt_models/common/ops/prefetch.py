"""Streams the static weights of a decode step from DRAM ahead of their use.

Outside of the feed-forward programs the DRAM would be idle. One program on cores of its own runs
next to the whole decode step: a core per DRAM bank reads the weights in the order of their use, and
writes them to a ring in the L1 of the bank's two workers. The streaming programs take their weights
from the ring instead of DRAM.

A ring is a sequence of slots of SLOT tiles. A worker's shards of an item (a weight tensor) fill
consecutive slots, the last slot of a shard possibly only in part. Slot n of the step lies in ring
slot n % slots; steps of 32 rows, which need more L1 themselves, have fewer slots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import ttnn

from tt_models.common.ops.guess import PARTS
from tt_models.common.ops.program import (
    cb,
    core_set,
    kernel,
    reader_config,
    writer_config,
)

if TYPE_CHECKING:
    from tt_models.common.ops.guess import ExpertGuess
    from tt_models.common.ops.placement import Placement


SLOT = 24  # tiles; every block that a kernel takes from the ring divides it
RING_SLOTS = 20
WIDE_RING_SLOTS = 12  # for steps of 32 rows
TILE = 32
TILE_BYTES = 1088  # bfloat8_b
STAGED = 8  # slots on a prefetch core; more gain nothing


@dataclass
class Item:
    """One weight tensor of the plan: shards of `shard_tiles` tiles, shard s in bank s % banks."""

    weight: ttnn.Tensor
    shard_tiles: int
    shards: int
    first: list[int]  # by worker, the number of slots before this item
    slots: list[int]  # by worker


type Fetch = tuple[Item, Prefetcher]


def fetched(prefetcher: Prefetcher | None, item: Item | None) -> Fetch | None:
    """Pair the planned weights with their prefetcher only while its ring is active."""
    if item is None or prefetcher is None or prefetcher.ring is None:
        return None
    return item, prefetcher


class Prefetcher:
    def __init__(self, place: Placement):
        self.place = place
        self.items: list[Item] = []
        self.totals = [0] * place.stride
        self.arrived = ttnn.create_global_semaphore(place.mesh, place.everywhere, 0)
        self.freed = [
            ttnn.create_global_semaphore(place.mesh, place.spare, 0)
            for _ in range(place.per_bank)
        ]
        # Workers of the bank that read weights themselves; the prefetcher leaves the bank to them.
        self.busy = ttnn.create_global_semaphore(place.mesh, place.spare, 0)
        self.ring: ttnn.Tensor | None = None
        self.slots = RING_SLOTS  # of the ring of the step that runs
        self.guess: ExpertGuess | None = None  # of the step that runs

    def add(self, weight: ttnn.Tensor, shard_tiles: int, shards: int) -> Item:
        """Append a tensor to the plan."""
        place = self.place
        per_shard = -(-shard_tiles // SLOT)
        slots = [
            per_shard * len(range(q, shards, place.stride)) for q in range(place.stride)
        ]
        item = Item(weight, shard_tiles, shards, list(self.totals), slots)
        self.totals = [a + b for a, b in zip(self.totals, slots)]
        self.items.append(item)
        return item

    def start(self, slots: int = RING_SLOTS, guess: ExpertGuess | None = None):
        """Allocate rings of `slots` slots and start the program. `stop` frees the rings after the step.
        guess: the program also brings the units of guessed experts."""
        place = self.place
        self.slots = slots
        self.guess = guess
        small = guess.start() if guess else None
        cores = place.grid.x * place.grid.y
        spec = ttnn.ShardSpec(
            place.everywhere,
            [TILE, slots * SLOT * TILE],
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        self.ring = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, cores * TILE, slots * SLOT * TILE]),
            ttnn.bfloat8_b,
            ttnn.TILE_LAYOUT,
            place.mesh,
            ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec
            ),
        )
        if guess:
            guess.locate()
        program = ttnn.MeshProgramDescriptor()
        for chip in range(2):
            at = ttnn.MeshCoordinate(0, chip)
            program[ttnn.MeshCoordinateRange(at, at)] = self._program(chip)
        ttnn.generic_op([i.weight for i in self.items] + [self.ring], program)
        if small:
            small.deallocate(True)

    def stop(self):
        if self.ring is not None:
            self.ring.deallocate(True)
            self.ring = None
        if self.guess is not None:
            self.guess.stop()
            self.guess = None

    def _program(self, chip: int):
        place, guess = self.place, self.guess
        workers = place.chips[chip][0]
        cores = place.prefetch_cores[chip]
        where = core_set(cores)
        shapes = sorted({(i.shard_tiles, i.shards) for i in self.items})
        ct = [
            place.banks,
            place.stride,
            SLOT,
            self.slots,
            TILE_BYTES,
            len(self.items),
            len(shapes),
        ] + [v for s in shapes for v in s]
        plan = [
            v
            for i in self.items
            for v in (
                i.weight.buffer_address(),
                shapes.index((i.shard_tiles, i.shards)),
            )
        ]
        assert self.ring is not None
        reader_rt: dict[ttnn.CoreCoord, list[int]] = {}
        writer_rt: dict[ttnn.CoreCoord, list[int]] = {}
        for bank, core in enumerate(cores):
            to = [
                place.noc(workers[bank + w * place.banks][2])
                for w in range(place.per_bank)
            ]
            reader_rt[core] = [bank, ttnn.get_global_semaphore_address(self.busy)]
            reader_rt[core] += plan
            writer_rt[core] = (
                [bank, self.ring.buffer_address()]
                + [ttnn.get_global_semaphore_address(self.arrived)]
                + [ttnn.get_global_semaphore_address(s) for s in self.freed]
                + [v for c in to for v in (c.x, c.y)]
                + plan
            )
            if guess:
                reader_rt[core] += [
                    ttnn.get_global_semaphore_address(guess.asked),
                    *guess.word_args(),
                    *(u.buffer_address() for u in guess.units),
                ]
                writer_rt[core] += [guess.address, guess.arrived_address()]
        cbs = [cb(0, STAGED * SLOT, ttnn.bfloat8_b, where)]
        defines: list[tuple[str, str]] = []
        if guess:
            part = guess.unit_bytes // PARTS
            cbs.append(cb(1, PARTS, guess.experts.dtype, where, page_size=part))
            cbs.append(cb(2, 4, ttnn.uint32, where, page_size=32))
            defines = guess.defines()
        kernels = []
        for noc in (0, 1):
            some = [
                c for c, n in zip(cores, place.streams[chip].prefetch_noc) if n == noc
            ]
            for name, config, rt in (
                ("prefetch_reader.cpp", reader_config(noc), reader_rt),
                ("prefetch_writer.cpp", writer_config(1 - noc), writer_rt),
            ):
                rt = {c: rt[c] for c in some}
                kernels.append(kernel(name, core_set(some), config, ct, rt, defines))
        sems: list[ttnn.SemaphoreDescriptor] = []
        if guess:
            cbs += guess.buffers(chip)
            kernels += guess.kernels(chip)
            sems = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, place.spare, 0)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    def buffer(self, index: int):
        """A circular buffer that lies on the ring."""
        return ttnn.cb_descriptor_from_sharded_tensor(index, self.ring)

    def bank_args(self, chip: int, q: int) -> list[int]:
        """Arguments of `DramClaim` (kernels/ring.hpp) for worker q."""
        core = self.place.noc(self.place.prefetch_cores[chip][q % self.place.banks])
        return [core.x, core.y, ttnn.get_global_semaphore_address(self.busy)]

    def reader_args(self, item: Item, chip: int, q: int) -> list[int]:
        """Arguments of `make_ring` (kernels/ring.hpp) for worker q."""
        place = self.place
        core = place.noc(place.prefetch_cores[chip][q % place.banks])
        return [
            ttnn.get_global_semaphore_address(self.arrived),
            core.x,
            core.y,
            ttnn.get_global_semaphore_address(self.freed[q // place.banks]),
            self.totals[q],
            item.first[q],
        ]
