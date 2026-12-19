"""LM head of one row of tiles of users, with the next token sampled on the device.

`SampleHead` streams the head weights like `LmHead` and leaves every user's MAX_TOP_K largest logits
of this chip's half of the vocabulary. `sample_step` draws the tokens from the lists of both chips
and updates the decode inputs for the next step.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.ops.lm_head import VocabProjection
from tt_models.common.ops.norm import f32_bits
from tt_models.common.ops.program import (
    accessor_args,
    cb,
    core_set,
    kernel,
    tile_rows,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tt_models.common.ops.placement import Placement, Workers


TILE = 32
MAX_TOP_K = 64
PAIR = 2  # words of a (key, token) pair
PARAMS = 8  # words per user of the sampling parameters


class SampleHead(VocabProjection):
    CB_SLOTS, CB_MAX = 2, 3

    def __init__(
        self,
        place: Placement,
        hidden: int,
        vocab_local: int,
        dtype: ttnn.DataType,
        memory: ttnn.MemoryConfig = ttnn.L1_MEMORY_CONFIG,
        vocab: int | None = None,
        keep: int = MAX_TOP_K,
    ):
        """vocab: the number of tokens on all chips, without the padding ids at the end. keep: how many candidates
        a worker keeps per user. Fewer save time, and a token is missed only if its worker has that many better ones:
        a worker's ids come in runs of 128 from all over the vocabulary."""
        super().__init__(place, hidden, vocab_local, dtype)
        self.vocab = vocab or vocab_local * place.mesh.get_num_devices()
        self.memory = memory
        self.keep = keep

    def __call__(self, x: ttnn.Tensor, weight: ttnn.Tensor):
        """x: `row_tiles` tensor of B users. Returns [1, 1, 1, B * MAX_TOP_K * 2] uint32: every user's
        (key, token) pairs, largest logit first."""
        mesh, batch = self.place.mesh, tile_rows(x)
        lists = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, batch * MAX_TOP_K * PAIR]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh,
            self.memory,
        )
        io = [x, weight, lists]
        self.place.run(
            io, lambda chip, w, hub: self._program_(x, weight, lists, chip, w, hub)
        )
        return lists

    def _program_(
        self,
        x: ttnn.Tensor,
        weight: ttnn.Tensor,
        out: ttnn.Tensor,
        chip: int,
        workers: Workers,
        hub_core: ttnn.CoreCoord,
    ):
        place, rows = self.place, tile_rows(x)
        everywhere = place.everywhere
        kept = self.keep * PAIR * 4  # bytes of a worker's list
        mine = -(-rows // place.stride)  # users a worker merges
        cbs = [
            cb(self.CB_MAX, 2, ttnn.float32, everywhere, rows=rows),
            cb(
                self.CB_SLOTS,
                1,
                ttnn.uint32,
                everywhere,
                (rows + mine * place.stride) * kept + mine * MAX_TOP_K * PAIR * 4,
            ),
        ]
        coords = [v for _, _, c in workers for v in noc_xy(place, c)]
        return self.projection(
            x,
            weight,
            workers,
            hub_core,
            name="sample",
            cbs=cbs,
            defines=[("BLOCK_MAX", str(self.CB_MAX))],
            writer_ct=[rows, MAX_TOP_K, self.vocab, self.keep] + accessor_args(out),
            writer_rt=lambda q, count: [
                q,
                count,
                chip * self.n_t * TILE,
                out.buffer_address(),
                *coords,
            ],
            hub_ct=accessor_args(x),
            hub_rt=[x.buffer_address()],
        )


def noc_xy(place: Placement, core: ttnn.CoreCoord):
    c = place.noc(core)
    return c.x, c.y


def sampling_params(
    rows: int,
    temperature: Sequence[float],
    top_k: Sequence[int],
    top_p: Sequence[float],
    seed: Sequence[int | None],
) -> torch.Tensor:
    """[rows, PARAMS] int32 words for `sample_step`, from one value per live row. A temperature of 0
    picks the largest logit, and a seed of None a random one."""
    out = torch.zeros(rows, PARAMS, dtype=torch.int64)
    for i, (t, k, p, s) in enumerate(zip(temperature, top_k, top_p, seed)):
        if t <= 0:
            continue
        if not 1 <= k <= MAX_TOP_K:
            raise ValueError(f"top_k {k} is not sampled on the device")
        s = random.getrandbits(64) if s is None else s & 0xFFFFFFFFFFFFFFFF
        words = [f32_bits(1.0 / t), k, f32_bits(p), s & 0xFFFFFFFF, s >> 32]
        out[i, : len(words)] = torch.tensor(words)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32)


def uniform(seed: int, position: int) -> float:
    """The random number of `sample_step` in [0, 1)."""
    m = (1 << 64) - 1
    h = (seed + (position + 1) * 0x9E3779B97F4A7C15) & m
    h = ((h ^ (h >> 33)) * 0xFF51AFD7ED558CCD) & m
    h = ((h ^ (h >> 33)) * 0xC4CEB9FE1A85EC53) & m
    return (((h ^ (h >> 33)) >> 32) >> 8) / 2**24


def sample_host(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int | None,
    position: int,
) -> int:
    """The token that `sample_step` draws from soft-capped float logits [V], up to rounding."""
    if temperature <= 0:
        return int(logits.argmax())
    seed = random.getrandbits(64) if seed is None else seed & 0xFFFFFFFFFFFFFFFF
    values, tokens = torch.sort(logits.double(), descending=True, stable=True)
    p = torch.softmax(values[:top_k] / temperature, -1)
    keep = torch.cumsum(p, -1) - p < top_p
    keep[0] = True
    edges = torch.cumsum(p[keep] / p[keep].sum(), -1)
    pick = int((edges <= uniform(seed, position)).sum())
    return int(tokens[min(pick, len(edges) - 1)])


def sample_step(
    place: Placement,
    lists: ttnn.Tensor,
    params: ttnn.Tensor,
    tokens: ttnn.Tensor,
    positions: ttnn.Tensor,
    rope_ids: ttnn.Tensor,
    cap: float,
):
    """lists [1, 1, chips, B * MAX_TOP_K * 2]: the gathered lists of `SampleHead`. params: [B, PARAMS]
    uint32. `cap`: the soft cap of the logits. Updates the decode inputs like `finish_step`."""
    batch, chips = tokens.shape[-1], lists.shape[2]
    cores = place.cores(batch)
    where = core_set(cores)
    size = chips * MAX_TOP_K * PAIR * 4 + 64 + 4 * 128
    root = place.noc(cores[0])
    io = [lists, params, tokens, positions, rope_ids]
    ct = [chips, batch, MAX_TOP_K, f32_bits(cap), root.x, root.y]
    ct += accessor_args(*io)
    addr = [t.buffer_address() for t in io]
    rt = {c: addr + [user] for user, c in enumerate(cores)}
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("sample_step.cpp", where, ttnn.ReaderConfigDescriptor(), ct, rt)
        ],
        semaphores=[ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, where, 0)],
        cbs=[cb(0, 1, ttnn.uint32, where, size)],
    )
    ttnn.generic_op(io, program)
