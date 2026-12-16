"""Brings gate/up units of routed experts to L1 before the routing is known.

A layer's experts are chosen from the residual stream after its attention, so their weights can only
be read when the DRAM has little time left, while it is nearly idle during the attention. But most of
the choice is known before: a linear map of the attention's input ranks the same experts high. So
cores next to the prefetcher guess `K` experts from that input, and the prefetcher reads their gate/up
units to L1 between its own slots. The experts' program then reads the units that nobody guessed into
the place of wrong guesses. A guess changes only when a weight is read, never the result.

Every bank deals its units of the guessed experts to its workers in turn (kernels/held.hpp).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ttnn

from tt_models.common.ops.program import (
    TILE_BYTES,
    cb,
    compute_config,
    core_set,
    kernel,
)
from tt_models.common.ops.router import PARTS as SHARDS

if TYPE_CHECKING:
    import torch

    from tt_models.common.ops.feed_forward import FeedForwardOp
    from tt_models.common.ops.placement import Placement


K = 8  # guessed experts; more find little more and take more L1
PARTS = 8  # pieces in which a unit passes through the prefetcher
TILE = 32
COLS = 4  # column tiles of the weights that guess, each on a core of its own
CB_X, CB_W, CB_LOGIT, CB_LISTS = 25, 26, 27, 28
SMALL = 48 * 1024  # L1 per core kept above the units for the small tensors of a step


def guess_weight(
    router: torch.Tensor, gamma: torch.Tensor, shift: torch.Tensor | None = None
) -> torch.Tensor:
    """[H, E] weights that guess the logits of `router` [H, E] from the normed input of the layer.

    The input carries the norm's weight `gamma` [H], which this divides out. shift: [H, E], what a fit
    adds to the router's weights, because the attention changes the residual stream.
    """
    weight = router if shift is None else router + shift
    return weight / gamma[:, None]


class ExpertGuess:
    """The held units of one step and the way guesses travel."""

    def __init__(
        self,
        place: Placement,
        experts: FeedForwardOp,
        layers: list[tuple[ttnn.Tensor, ttnn.Tensor]],
    ):
        """layers: the weights that guess (`guess_weight` as `router_shards`) and the gate/up weights of
        the layers that guess, in their order."""
        self.place, self.experts = place, experts
        assert experts.experts == COLS * TILE
        self.weights = [w for w, _ in layers]
        self.units = [u for _, u in layers]
        per_bank = -(-K * experts.i_t // place.banks)
        self.slots = -(-per_bank // place.per_bank)
        self.unit_bytes = experts.gu_tiles * TILE_BYTES[experts.dtype]
        both = place.everywhere.merge(place.spare)
        self.asked = ttnn.create_global_semaphore(place.mesh, both, 0)
        self.inputs = ttnn.create_global_semaphore(place.mesh, both, 0)
        self.inbox: ttnn.Tensor | None = (
            None  # the input of the layer, on the cores that guess
        )
        self.arrived = ttnn.create_global_semaphore(place.mesh, both, 0)
        self.words = [
            ttnn.create_global_semaphore(place.mesh, both, 0) for _ in range(-(-K // 4))
        ]
        self.held: ttnn.Tensor | None = None
        self.address = 0  # of `held`, where the prefetcher of the step writes

    def hold(self):
        """Allocate the units of a layer. Only then may its guess start."""
        self.held = self._allocate()
        if self.held.buffer_address() != self.address:
            raise RuntimeError(
                "the prefetcher expects the held units at another address"
            )

    def release(self):
        if self.held is not None:
            self.held.deallocate(True)
            self.held = None

    def locate(self):
        """Find the address of the units before the prefetcher starts."""
        held = self._allocate()
        self.address = held.buffer_address()
        held.deallocate(True)

    def _allocate(self) -> ttnn.Tensor:
        """Room for the units in the L1 of every worker."""
        place, tiles = self.place, self.slots * self.experts.gu_tiles
        spec = ttnn.ShardSpec(
            place.everywhere, [TILE, tiles * TILE], ttnn.ShardOrientation.ROW_MAJOR
        )
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, place.grid.x * place.grid.y * TILE, tiles * TILE]),
            self.experts.dtype,
            ttnn.TILE_LAYOUT,
            place.mesh,
            ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec
            ),
        )

    def start(self) -> ttnn.Tensor:
        """Allocate what one step needs besides `held`, before the prefetcher's ring. Returns a tensor
        to free after the ring is allocated: later small tensors take its place, so that none lies on
        the buffers of the prefetch cores."""
        place = self.place
        spec = ttnn.ShardSpec(
            place.spare, [1, 32 * self.experts.h_t], ttnn.ShardOrientation.ROW_MAJOR
        )
        cores = place.spare.num_cores()
        self.inbox = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, cores, 32 * self.experts.h_t]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            place.mesh,
            ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec
            ),
        )
        grid = place.mesh.compute_with_storage_grid_size()
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, grid.x * grid.y, SMALL // 4]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            place.mesh,
            ttnn.L1_MEMORY_CONFIG,
        )

    def stop(self):
        if self.inbox is not None:
            self.inbox.deallocate(True)
            self.inbox = None

    def defines(self) -> list[tuple[str, str]]:
        values = {
            "GUESS_K": K,
            "GUESS_LAYERS": len(self.units),
            "HELD_UNITS": self.experts.i_t,
            "HELD_SLOTS": self.slots,
            "HELD_WORKERS": self.place.per_bank,
            "HELD_BYTES": self.unit_bytes,
            "HELD_PARTS": PARTS,
        }
        return [(k, str(v)) for k, v in values.items()]

    def word_args(self) -> list[int]:
        """Arguments of `Guess` (kernels/held.hpp)."""
        return [ttnn.get_global_semaphore_address(w) for w in self.words]

    def arrived_address(self) -> int:
        return ttnn.get_global_semaphore_address(self.arrived)

    def held_args(self) -> list[int]:
        """Arguments of the experts' reader from its semaphore of arrived units on."""
        return [self.arrived_address(), *self.word_args()]

    def input_defines(self) -> list[tuple[str, str]]:
        return [
            ("GUESS_INPUTS", str(COLS)),
            ("GUESS_INPUT_TILES", str(self.experts.h_t)),
        ]

    def input_args(self, chip: int, x: ttnn.Tensor) -> list[int]:
        """Where the hub sends `x`, the normed input of the layer, which lies in its L1."""
        assert self.inbox is not None
        assert x.memory_config().is_sharded()
        return [
            self.inbox.buffer_address(),
            ttnn.get_global_semaphore_address(self.inputs),
            *self._packed(self._cores(chip)),
            x.buffer_address(),
        ]

    def _packed(self, cores: list[ttnn.CoreCoord]) -> list[int]:
        return [c.x << 16 | c.y for c in map(self.place.noc, cores)]

    def _cores(self, chip: int) -> list[ttnn.CoreCoord]:
        """Cores next to the prefetcher's, one per column tile of the weights."""
        place = self.place
        used = {(c.x, c.y) for c in place.prefetch_cores[chip]}
        x0, x1 = place.grid.x, place.mesh.compute_with_storage_grid_size().x
        spare = [(x, y) for y in range(place.grid.y) for x in range(x0, x1)]
        free = [ttnn.CoreCoord(*c) for c in spare if c not in used]
        if len(free) < COLS:
            raise ValueError(f"guessing needs {COLS} cores next to the prefetcher's")
        return free[:COLS]

    def buffers(self, chip: int) -> list[ttnn.CBDescriptor]:
        where = core_set(self._cores(chip))
        x = ttnn.cb_descriptor_from_sharded_tensor(CB_X, self.inbox)
        x.format_descriptors = cb(
            CB_X, 1, ttnn.bfloat16, where, rows=1
        ).format_descriptors  # tiles instead of rows
        return [
            x,
            cb(CB_W, self.experts.h_t, ttnn.bfloat16, where),
            cb(CB_LOGIT, 1, ttnn.float32, where, rows=1),
            cb(CB_LISTS, 1, ttnn.uint32, where, page_size=COLS * 8 * K),
        ]

    def kernels(self, chip: int) -> list[ttnn.KernelDescriptor]:
        """The kernels that guess, as part of the prefetcher's program. They use semaphore 0."""
        place, cores = self.place, self._cores(chip)
        where, k = core_set(cores), self.experts.h_t
        first = place.noc(cores[0])
        targets = place.prefetch_cores[chip] + [c for _, _, c in place.chips[chip][0]]
        send = [
            ttnn.get_global_semaphore_address(self.asked),
            *self.word_args(),
            *self._packed(targets),
        ]
        weights = [w.buffer_address() for w in self.weights]
        inputs = ttnn.get_global_semaphore_address(self.inputs)
        defines = [("TILE_H", "1"), ("LAYERS", str(len(weights))), ("GUESS_K", str(K))]
        return [
            kernel(
                "guess_reader.cpp",
                where,
                ttnn.ReaderConfigDescriptor(),
                [CB_X, CB_W, k, SHARDS, place.banks],
                {c: [i, inputs, *weights] for i, c in enumerate(cores)},
                defines,
            ),
            kernel(
                "router_compute.cpp",
                where,
                compute_config(ttnn.MathFidelity.HiFi3, full_sync=True),
                [CB_X, CB_W, CB_LOGIT, k],
                None,
                defines,
            ),
            kernel(
                "guess_writer.cpp",
                where,
                ttnn.WriterConfigDescriptor(),
                [CB_LOGIT, CB_LISTS, COLS, place.banks, len(targets)],
                {
                    c: [i, first.x, first.y] + (send if i == 0 else [])
                    for i, c in enumerate(cores)
                },
                defines,
            ),
        ]
