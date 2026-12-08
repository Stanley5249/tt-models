"""LM head of one row of tiles of users with the greedy token picked on device.

`LmHead` streams the head weights like `DramLinear`. Its workers write the fp32
logits to DRAM and track every user's maximum on the way; the hub merges the
workers' results into one (value, token) pair per user for this chip's half of
the vocabulary. `finish_step` merges the two halves after an all-gather and
updates the decode inputs for the next step.

A greedy step needs no logits: without a logits buffer the workers only keep the
maxima, and every tie goes to the lowest token id, so the token is the exact argmax
of the full head. With `candidates` the result also holds every worker's pair, the
best token of its part of the vocabulary, for an exact rescoring of a coarse head.
"""

import ttnn

from tt_models.models.gemma4.ops.dram_linear import DramLinear
from tt_models.models.gemma4.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
    on_hub,
    tile_bytes,
    tile_rows,
)

TILE = 32
BEST_WORDS = 2 * TILE  # (value bits, token id) per user


class LmHead(DramLinear):
    CB_BEST, CB_ROWS, CB_MAX = 2, 3, 5

    def __init__(
        self, place, hidden: int, vocab_local: int, dtype, candidates: bool = False
    ):
        super().__init__(place, hidden, vocab_local, 4, dtype, out_dtype=ttnn.float32)
        self.candidates = candidates

    def allocate_logits(self, batch: int):
        """One row-major DRAM page of this chip's logits per user."""
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, batch, self.n]),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
            self.place.mesh,
            ttnn.DRAM_MEMORY_CONFIG,
        )

    def __call__(self, x, weight, logits=None):
        """x: `row_tiles` tensor of B users, or [1, 1, B, H] TILE. Writes the logits, if a buffer is given;
        returns [1, 1, 1, 64] uint32 (value bits, token) pairs; with `candidates` [1, 1, 1,
        64 * (1 + workers)]: the best pairs, then every worker's."""
        mesh = self.place.mesh
        slots = 1 + self.place.stride if self.candidates else 1
        best = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, BEST_WORDS * slots]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh,
            ttnn.L1_MEMORY_CONFIG,
        )
        program = ttnn.MeshProgramDescriptor()
        for chip, (workers, hub) in enumerate(self.place.chips):
            at = ttnn.MeshCoordinate(0, chip)
            program[ttnn.MeshCoordinateRange(at, at)] = self._head_program(
                x, weight, logits, best, workers, hub, chip
            )
        io = [x, weight] + ([logits] if logits is not None else []) + [best]
        return ttnn.generic_op(io, program)

    def _head_program(self, x, weight, logits, best, workers, hub_core, chip):
        place = self.place
        work_set = core_set([c for _, _, c in workers])
        everywhere = place.everywhere
        hub = place.noc(hub_core)
        slot = BEST_WORDS * 4
        rows = tile_rows(x)
        batch = rows if x.layout == ttnn.ROW_MAJOR_LAYOUT else x.shape[2]
        cbs = [
            cb(self.CB_X, self.k_t, ttnn.bfloat16, everywhere, rows=rows),
            cb(self.CB_W, 4 * self.chunk * self.cols, self.dtype, everywhere),
            cb(self.CB_OUT, 2 * self.cols, self.out_dtype, everywhere, rows=rows),
            cb(self.CB_BEST, 1 + place.stride, ttnn.uint32, everywhere, slot),
        ]
        if logits is None:  # the best token only
            cbs.append(cb(self.CB_MAX, 2, ttnn.float32, everywhere, rows=rows))
        else:
            row_bytes = self.cols * TILE * 4
            cbs.append(cb(self.CB_ROWS, 2 * batch, ttnn.uint32, work_set, row_bytes))
        sems = [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, everywhere, 0)
            for i in range(2)
        ]
        common = [
            self.k_t,
            self.n_t,
            self.cols,
            self.chunk,
            place.banks,
            place.stride,
            TILE_BYTES[self.dtype],
            tile_bytes(self.out_dtype, rows),
            0,
            0,
            0,
        ]
        writer_ct = common + [batch, hub.x, hub.y] + accessor_args(logits or best)
        hub_ct = common + place.mcast_args() + [batch] + accessor_args(x, best)
        reader_rt, writer_rt, compute_rt = {}, {}, {}
        for q, (bank, _, core) in enumerate(workers):
            count = len(range(q, self.blocks, place.stride))
            reader_rt[core] = [weight.buffer_address(), bank, q, count]
            writer_rt[core] = [
                (logits or best).buffer_address(),
                q,
                count,
                chip * self.n_t * TILE,
            ]
            compute_rt[core] = [count, 0]
        defines = [
            ("MM_FIDELITY", f"MathFidelity::{self.fidelity.name}"),
            ("TILE_H", str(rows)),
        ] + on_hub(x)
        if logits is None:
            defines += [("NO_LOGITS", "1"), ("BLOCK_MAX", str(self.CB_MAX))]
        if self.candidates:
            defines.append(("ALL_BEST", "1"))
        kernels = place.stream_kernels(
            workers,
            "linear_reader.cpp",
            "lm_head_writer.cpp",
            common,
            writer_ct,
            reader_rt,
            writer_rt,
            defines,
        ) + [
            kernel(
                "linear_compute.cpp",
                work_set,
                compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
                common,
                compute_rt,
                defines,
            ),
            kernel(
                "lm_head_hub.cpp",
                core_set([hub_core]),
                ttnn.WriterConfigDescriptor(),
                hub_ct,
                {hub_core: [x.buffer_address(), best.buffer_address()]},
                defines,
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


def finish_step(gathered, tokens, positions, rope_ids):
    """gathered [1, 1, chips, 64]: every chip's (value bits, token) pairs.

    Writes each user's best token to `tokens` ([1, B] uint32) and advances `positions` ([B] int32,
    negative entries stay) and `rope_ids` ([1, B] uint32).
    """
    core = ttnn.CoreCoord(0, 0)
    where = core_set([core])
    batch = tokens.shape[-1]
    chips = gathered.shape[2]
    page = 4 * BEST_WORDS
    cbs = [cb(0, chips + 4, ttnn.uint32, where, page)]
    io = [gathered, tokens, positions, rope_ids]
    ct = [chips, batch, page] + accessor_args(*io)
    rt = {core: [t.buffer_address() for t in io]}
    kernels = [kernel("finish_step.cpp", where, ttnn.ReaderConfigDescriptor(), ct, rt)]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op(io, program)
