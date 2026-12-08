"""Gated DeltaNet decode core of Qwen4 as one program per chip (see kernels/gdn.hpp).

Each chip owns half of the key and value heads, and core h runs local value head h. The program
takes the chip's input projection (q, k, v, z, a and b of its heads) and leaves the gated, normed
head outputs for the output projection.

Per layer, the cache holds the last convolution inputs, the fp32 recurrent state before the last
step, and what that step adds to it per token (K^T, D and G, see kernels/gdn.hpp). The meta tensor
of the next step says how many of those tokens were accepted, and the step folds them in first, so
a rejected draft costs nothing to undo.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import ttnn

from tt_models.models.gemma4.ops.norm import f32_bits
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
    reader_config,
    writer_config,
)

KERNELS = Path(__file__).with_name("kernels")
TILE = 32
DIM = 128
D_T = DIM // TILE
CH = 3 * D_T
TAPS = 4
S_T = D_T * D_T
MAX_ROWS = 8

CB = {
    "XEXT": 0, "XS": 1, "CW": 2, "QKV": 3, "Z": 4, "AB": 5, "C": 6, "ONES": 7, "SQ": 8, "INV": 9, "QKVN": 10, "EGB": 11, "META": 12,
    "SX": 13, "S": 14, "PREV": 15, "KTP": 16, "SIG": 17, "GB": 18, "GW": 19, "K": 20, "TOKF": 21, "GAMS": 22, "QKB": 23, "R": 24,
    "LA": 25, "KTC": 26, "D": 27, "O": 28, "OUT": 29, "KT": 30,
}  # fmt: skip
K_TILES = 4


def factors(rows: int) -> int:
    """Factors (I + X^(2^i)) of the inverse in kernels/gdn.hpp."""
    return max(1, rows.bit_length())


def tiles_wide(t: torch.Tensor) -> torch.Tensor:
    """[N, 32, 32] tiles -> [1, 1, 32, N * 32], whose tile pages are the N tiles in order."""
    return t.permute(1, 0, 2).reshape(1, 1, TILE, -1)


def from_tiles_wide(t: torch.Tensor) -> torch.Tensor:
    """Inverse of `tiles_wide`."""
    return t.reshape(TILE, -1, TILE).permute(1, 0, 2)


def state_tiles(state: torch.Tensor) -> torch.Tensor:
    """[..., 128, 128] -> [N, 32, 32] tiles in (i, j) order per matrix."""
    s = state.reshape(-1, D_T, TILE, D_T, TILE).permute(0, 1, 3, 2, 4)
    return s.reshape(-1, TILE, TILE)


def state_from_tiles(t: torch.Tensor) -> torch.Tensor:
    """Inverse of `state_tiles`: [N, 32, 32] -> [N // 16, 128, 128]."""
    s = t.reshape(-1, D_T, D_T, TILE, TILE).permute(0, 1, 3, 2, 4)
    return s.reshape(-1, DIM, DIM)


@dataclass
class GdnWeights:
    """Device weights of one layer's core, different on every chip."""

    conv: dict[
        int, ttnn.Tensor
    ]  # per step rows T, one page per head: CH * TAPS short tiles of
    # T rows, the tap's weights on every row
    consts: ttnn.Tensor  # fp32 tiles: dt_bias, -exp(A_log) in head columns, norm weight


@dataclass
class GdnCache:
    """One layer's convolution history and recurrent states."""

    hist: ttnn.Tensor  # [HV * CH] tiles: rows a .. a + 2 are the last inputs
    state: ttnn.Tensor  # fp32 [HV * S_T] tiles: the state before the last step
    kt: ttnn.Tensor  # [HV * D_T] tiles: [q; k]^T of the last step
    d: ttnn.Tensor  # fp32 [HV * D_T] tiles: D of the last step in rows T..2T-1
    g: ttnn.Tensor  # fp32 [HV] tiles: G of the last step in column 0


class GatedDeltaNet:
    """The program; one instance serves every GDN layer of the model."""

    def __init__(
        self,
        place: Placement,
        k_heads: int,
        v_heads: int,
        eps: float,
    ):
        self.place = place
        self.mesh = place.mesh
        chips = self.mesh.get_num_devices()
        self.kh = k_heads // chips
        self.hv = v_heads // chips
        self.group = v_heads // k_heads
        self.eps = eps
        assert 2 * self.hv <= TILE, "a and b of the chip's heads share a tile"
        # q, k, v, z of the chip's heads, then a | b
        self.q0 = 0
        self.k0 = self.kh * D_T
        self.v0 = 2 * self.kh * D_T
        self.z0 = self.v0 + self.hv * D_T
        self.ab = self.z0 + self.hv * D_T
        self.proj_tiles = self.ab + 1
        self.out_tiles = self.hv * D_T
        # head h runs on bank worker h: bank h % banks, the (h // banks)-th worker of that bank
        self.banks = place.banks
        assert self.hv <= len(place.chips[0][0])
        self.cores = []
        for chip, (bank_workers, _hub) in enumerate(place.chips):
            pool = [c for _, _, c in bank_workers] + place.idle[chip]
            self.cores.append(pool[: self.hv])
        self.mapper = ttnn.ShardTensorToMesh(self.mesh, dim=0)

    # ---- host layouts

    def chip_channels(self, chip: int) -> list[torch.Tensor]:
        """Per local value head, the 12 * 32 conv channels it reads: q and k of its key head, its v."""
        key_dim = 2 * self.kh * DIM  # global q width = k width
        out = []
        for h in range(self.hv):
            kh = chip * self.kh + h // self.group
            vh = chip * self.hv + h
            q = torch.arange(kh * DIM, (kh + 1) * DIM)
            k = key_dim + q
            v = 2 * key_dim + torch.arange(vh * DIM, (vh + 1) * DIM)
            out.append(torch.cat([q, k, v]))
        return out

    def conv_rows(self, conv: torch.Tensor, rows: int) -> torch.Tensor:
        """conv [C, 1, 4] -> per chip [hv, CH * TAPS * 32 * rows]: every head's short tiles of the
        tap weights, so that its reader fetches them in one read."""
        chips = []
        for chip in range(self.mesh.get_num_devices()):
            heads = []
            for channels in self.chip_channels(chip):
                w = conv[channels, 0, :].float()  # [384, 4]
                w = w.reshape(CH, 2, 16, TAPS).permute(
                    0, 3, 1, 2
                )  # [c, tau, face, col]
                heads.append(
                    w[:, :, :, None, :].expand(-1, -1, -1, rows, -1).reshape(-1)
                )
            chips.append(torch.stack(heads)[None])
        return torch.cat(chips)[:, None]

    def pack_weights(self, a_log, dt_bias, norm) -> torch.Tensor:
        """a_log [HVg], dt_bias [HVg], norm [128] -> per chip stacked host tensors."""
        consts = []
        chips = self.mesh.get_num_devices()
        for chip in range(chips):
            heads = slice(chip * self.hv, (chip + 1) * self.hv)
            c = torch.zeros(2 + D_T, TILE)
            c[0, : self.hv] = dt_bias[heads].float()
            c[1, : self.hv] = -a_log[heads].float().exp()
            c[2:] = norm.float().reshape(D_T, TILE)
            consts.append(tiles_wide(c[:, None, :].expand(-1, TILE, -1)))
        return torch.cat(consts)

    def upload(self, conv, a_log, dt_bias, norm, rows=(1,)) -> GdnWeights:
        """`rows`: the step sizes T the weights serve."""
        assert self.head_tiles(1) == self.hv, "one page per head, in head order"

        def put(t, dtype, layout):
            return ttnn.from_torch(
                t,
                dtype=dtype,
                layout=layout,
                device=self.mesh,
                mesh_mapper=self.mapper,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        bf16, f32 = ttnn.bfloat16, ttnn.float32
        cw = {
            r: put(self.conv_rows(conv, r), bf16, ttnn.ROW_MAJOR_LAYOUT) for r in rows
        }
        consts = put(self.pack_weights(a_log, dt_bias, norm), f32, ttnn.TILE_LAYOUT)
        return GdnWeights(cw, consts)

    def head_pages(self, n: int) -> torch.Tensor:
        """[hv, n] pages of the tiles of every head in a per-head tensor: a head's tiles stay in the
        DRAM bank next to its core (head_page in kernels/gdn.hpp)."""
        h = torch.arange(self.hv)[:, None]
        k = torch.arange(n)[None, :]
        return h % self.banks + self.banks * ((h // self.banks) * n + k)

    def head_tiles(self, n: int) -> int:
        """Pages of a per-head tensor of `n` tiles per head."""
        return int(self.head_pages(n).max()) + 1

    def to_heads(self, t: torch.Tensor) -> torch.Tensor:
        """[hv, n, 32, 32] -> [head_tiles(n), 32, 32] in page order, zeros in unused pages."""
        n = t.shape[1]
        out = torch.zeros(self.head_tiles(n), TILE, TILE, dtype=t.dtype)
        out[self.head_pages(n).reshape(-1)] = t.reshape(-1, TILE, TILE)
        return out

    def from_heads(self, t: torch.Tensor, n: int) -> torch.Tensor:
        """Inverse of `to_heads`."""
        return t[self.head_pages(n).reshape(-1)].reshape(self.hv, n, TILE, TILE)

    def cache(self) -> GdnCache:
        chips = self.mesh.get_num_devices()

        def zeros(tiles, dtype):
            return ttnn.from_torch(
                torch.zeros(chips, 1, TILE, tiles * TILE),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=self.mapper,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        f32 = ttnn.float32
        return GdnCache(
            zeros(self.head_tiles(CH), ttnn.bfloat16),
            zeros(self.head_tiles(S_T), f32),
            zeros(self.head_tiles(D_T), ttnn.bfloat16),
            zeros(self.head_tiles(D_T), f32),
            zeros(self.head_tiles(1), f32),
        )

    def meta(self, accepted: int, last_rows: int) -> ttnn.Tensor:
        """The meta tensor: `accepted` of the `last_rows` tokens of the last step continue."""
        assert 0 <= accepted <= last_rows <= MAX_ROWS
        words = torch.zeros(1, 1, 1, 8, dtype=torch.int32)
        words[..., 0], words[..., 1] = accepted, max(last_rows, 1)
        return ttnn.from_torch(
            words,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    # ---- the program

    def __call__(
        self,
        proj: ttnn.Tensor,
        weights: GdnWeights,
        cache: GdnCache,
        meta: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """proj: `row_tiles` [proj_tiles] of the step's rows. Returns `row_tiles` [out_tiles] on the hub."""
        rows = proj.shape[3] // TILE
        assert rows <= MAX_ROWS
        out = self.place.row_tiles(self.out_tiles, rows)
        c = cache
        io = [
            proj,
            weights.conv[rows],
            weights.consts,
            c.hist,
            c.state,
            c.kt,
            c.d,
            c.g,
            meta,
            out,
        ]
        self.place.run(
            io,
            lambda chip, _w, _h: self._program(
                chip, rows, proj, weights, cache, meta, out
            ),
        )
        return out

    def _program(self, chip, rows, proj, weights, cache, meta, out):
        cores = self.cores[chip]
        where = core_set(cores)
        bf16, f32 = ttnn.bfloat16, ttnn.float32

        def short(name, pages, fmt):
            return cb(CB[name], pages, fmt, where, rows=rows)

        def full(name, pages, fmt):
            return cb(CB[name], pages, fmt, where)

        def raw(name, pages, size):
            return cb(CB[name], pages, bf16, where, page_size=size)

        la = 2 + 2 * factors(rows) + 1
        cbs = [
            full("XEXT", CH, bf16),
            short("XS", CH * TAPS, bf16),
            short("CW", CH * TAPS, bf16),
            short("QKV", CH, bf16),
            short("Z", D_T, bf16),
            short("AB", 1, bf16),
            short("C", 2 + D_T, f32),
            full("ONES", 1, bf16),
            short("SQ", 2, f32),
            short("INV", 2, f32),
            short("QKVN", CH, bf16),
            short("EGB", 2, f32),
            raw("META", 1, 32),
            full("SX", S_T, f32),
            full("S", S_T, f32),
            full("PREV", D_T + 1, f32),
            full("KTP", D_T, bf16),
            raw("SIG", 1, 16),
            full("GB", 2, f32),
            full("GW", 1, f32),
            full("K", K_TILES, bf16),
            full("TOKF", 2 * D_T, bf16),
            full("GAMS", 2, f32),
            full("QKB", D_T, f32),
            full("R", D_T, f32),
            full("LA", la, f32),
            full("KTC", D_T, bf16),
            full("D", D_T, f32),
            short("O", D_T, f32),
            short("OUT", D_T, bf16),
            full("KT", D_T, bf16),
        ]
        common = [
            rows,
            self.q0,
            self.k0,
            self.v0,
            self.z0,
            self.ab,
            self.group,
            self.hv,
            self.banks,
        ]
        defines = [("TILE_H", str(rows))]
        reads = (
            proj,
            cache.hist,
            cache.state,
            cache.kt,
            cache.d,
            cache.g,
            weights.conv[rows],
            weights.consts,
            meta,
        )
        writes = (cache.state, cache.kt, cache.d, cache.g, out)
        reader_ct = common + accessor_args(*reads)
        writer_ct = common + accessor_args(*writes)
        addrs = [t.buffer_address() for t in reads]
        reader_rt = {c: addrs + [h] for h, c in enumerate(cores)}
        waddrs = [t.buffer_address() for t in writes]
        writer_rt = {c: waddrs + [h] for h, c in enumerate(cores)}
        compute_rt = {c: [h, f32_bits(self.eps)] for h, c in enumerate(cores)}
        # a head's core reads its bank over NoC w % 2 for the w-th worker of the bank (as the
        # streaming workers do) and writes over the other one
        kernels = []
        for noc in (0, 1):
            group = [c for h, c in enumerate(cores) if (h // self.banks) % 2 == noc]
            if not group:
                continue
            at = core_set(group)
            kernels += [
                kernel(
                    str(KERNELS / "gdn_reader.cpp"),
                    at,
                    reader_config(noc),
                    reader_ct,
                    {c: reader_rt[c] for c in group},
                    defines,
                ),
                kernel(
                    str(KERNELS / "gdn_writer.cpp"),
                    at,
                    writer_config(1 - noc),
                    writer_ct,
                    {c: writer_rt[c] for c in group},
                    defines,
                ),
            ]
        kernels.append(
            kernel(
                str(KERNELS / "gdn_compute.cpp"),
                where,
                compute_config(
                    ttnn.MathFidelity.HiFi3,
                    fp32=True,
                    full_sync=True,
                    fp32_cbs=(CB["SX"], CB["C"]),
                ),
                common,
                compute_rt,
                defines,
            )
        )
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
