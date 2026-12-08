"""LM head of one row of tiles of users, with the next token sampled on the device.

`SampleHead` streams the head weights like `LmHead` and leaves every user's MAX_TOP_K largest logits
of this chip's half of the vocabulary. `sample_step` draws the tokens from the lists of both chips
and updates the decode inputs for the next step.
"""

import random

import torch
import ttnn

from tt_models.models.gemma4.ops.dram_linear import DramLinear
from tt_models.models.gemma4.ops.norm import f32_bits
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
MAX_TOP_K = 64
PAIR = 2  # words of a (key, token) pair
PARAMS = 8  # words per user of the sampling parameters


class SampleHead(DramLinear):
    CB_SLOTS, CB_MAX = 2, 3

    def __init__(
        self, place, hidden: int, vocab_local: int, dtype, memory=ttnn.L1_MEMORY_CONFIG
    ):
        super().__init__(place, hidden, vocab_local, 4, dtype, out_dtype=ttnn.float32)
        self.memory = memory

    def __call__(self, x, weight):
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

    def _program_(self, x, weight, out, chip, workers, hub_core):
        place, rows = self.place, tile_rows(x)
        work_set, everywhere = core_set([c for _, _, c in workers]), place.everywhere
        lists = rows * MAX_TOP_K * PAIR * 4  # bytes of all users' lists
        mine = -(-rows // place.stride)  # users a worker merges
        cbs = [
            cb(self.CB_MAX, 2, ttnn.float32, everywhere, rows=rows),
            cb(self.CB_X, self.k_t, ttnn.bfloat16, everywhere, rows=rows),
            cb(self.CB_W, 4 * self.chunk * self.cols, self.dtype, everywhere),
            cb(self.CB_OUT, 2 * self.cols, self.out_dtype, everywhere, rows=rows),
            cb(
                self.CB_SLOTS,
                1,
                ttnn.uint32,
                everywhere,
                lists + mine * place.stride * lists // rows,
            ),
        ]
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
        hub_ct = common + place.mcast_args() + accessor_args(x)
        coords = [v for _, _, c in workers for v in noc_xy(place, c)]
        reader_rt, writer_rt, compute_rt = {}, {}, {}
        for q, (bank, _, core) in enumerate(workers):
            count = len(range(q, self.blocks, place.stride))
            reader_rt[core] = [weight.buffer_address(), bank, q, count]
            writer_rt[core] = [q, count, chip * self.n_t * TILE, out.buffer_address()]
            writer_rt[core] += coords
            compute_rt[core] = [count, 0]
        defines = [
            ("MM_FIDELITY", f"MathFidelity::{self.fidelity.name}"),
            ("TILE_H", str(rows)),
            ("BLOCK_MAX", str(self.CB_MAX)),
        ] + on_hub(x)
        kernels = place.stream_kernels(
            workers,
            "linear_reader.cpp",
            "sample_writer.cpp",
            common,
            common + [rows, MAX_TOP_K] + accessor_args(out),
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
                "sample_hub.cpp",
                core_set([hub_core]),
                ttnn.WriterConfigDescriptor(),
                hub_ct,
                {hub_core: [x.buffer_address()]},
                defines,
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


def noc_xy(place, core):
    c = place.noc(core)
    return c.x, c.y


def sampling_params(rows: int, temperature, top_k, top_p, seed) -> torch.Tensor:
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


def sample_host(logits, temperature, top_k, top_p, seed, position) -> int:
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
    place,
    lists,
    params,
    tokens,
    positions,
    rope_ids,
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
