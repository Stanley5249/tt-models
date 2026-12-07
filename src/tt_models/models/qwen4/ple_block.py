"""Qwen4's PLE block in decode: hashed n-gram features added to every residual stream.

The host hashes the tokens and gathers their n-gram embedding rows (see `HostPLE`); this block takes
them as a [1, 1, 32, E] tile tensor. Both chips compute the whole block on replicated weights, so the
residual streams stay replicated.

    key_s = norm_key(key_proj(e))_s, value = value_proj(e), query_s = norm_query(x)_s
    gate_s = signed_sqrt(key_s . query_s / sqrt(H)), gated_s = sigmoid(gate_s) * value
    x_s += gated_s + silu(dilated_conv(norm_conv(gated)_s))

The convolution has 4 taps at a dilation of 3, so it keeps the last 9 inputs. Its taps and the shift
of its history are 0/1 matmuls over [history; this step], in tiles of 32 rows.

This first version uses TTNN ops on [1, S, 32, H] tiles (streams in dim 1, tokens in the rows) and
converts the residual from and to `row_tiles`.
"""

import torch
import ttnn

from tt_models.models.gemma4.common import HIFI3, TILE, WeightLoader
from tt_models.models.gemma4.ops.program import row_tiles
from tt_models.models.qwen4.checkpoint import Weights

TAPS = 4
DILATION = 3
HISTORY = (TAPS - 1) * DILATION  # inputs the convolution keeps


def shift_matrices(rows: int) -> torch.Tensor:
    """[TAPS + 1, 32, 64] 0/1 matrices over [history (rows 0..8); this step (rows 32..)]: tap j of
    output row r reads input r + 3j of the sequence history + step, and the last one selects the
    next history."""
    m = torch.zeros(TAPS + 1, TILE, 2 * TILE)

    def at(i):  # sequence index -> row of [history; step]
        return i if i < HISTORY else TILE + i - HISTORY

    for j in range(TAPS):
        for r in range(rows):
            m[j, r, at(r + DILATION * j)] = 1.0
    for i in range(HISTORY):
        m[TAPS, i, at(rows + i)] = 1.0
    return m


class PleBlock:
    def __init__(self, loader: WeightLoader, weights: Weights, cfg, idx: int):
        self.mesh = loader.mesh
        self.streams = cfg.hc_count
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        S, H = self.streams, self.hidden
        p = f"model.language_model.layers.{idx}.ple."

        def get(name):
            return weights.tensor(p + name)

        def kv():  # [E, S * H + H]: the keys of the streams, then the value
            return torch.cat([get("key_proj.weight"), get("value_proj.weight")]).T

        self.kv = loader.put(f"L{idx}.ple_kv", kv, ttnn.bfloat8_b)

        def streams(t):  # [S * H] -> [1, S, 1, H]
            return t.float().reshape(1, S, 1, H)

        def rep(name, build, dtype=ttnn.bfloat16):
            return loader.put(f"L{idx}.ple_{name}", build, dtype)

        self.g_key = rep("g_key", lambda: streams(1.0 + get("norm_key.weight").float()))
        self.g_query = rep(
            "g_query", lambda: streams(1.0 + get("norm_query.weight").float())
        )
        self.g_conv = rep(
            "g_conv", lambda: streams(1.0 + get("norm_conv.weight").float())
        )
        conv = get("conv1d.weight")  # [S * H, 1, TAPS]
        self.taps = [
            rep(f"tap{j}", lambda j=j: streams(conv[:, 0, j])) for j in range(TAPS)
        ]
        self.shifts = {}  # by rows

    def history(self) -> ttnn.Tensor:
        """The convolution history: the last 9 inputs in rows 0..8."""
        return ttnn.from_torch(
            torch.zeros(1, self.streams, TILE, self.hidden),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _shift(self, rows: int):
        if rows not in self.shifts:
            m = shift_matrices(rows)[None].expand(self.streams, -1, -1, -1)
            self.shifts[rows] = [
                ttnn.from_torch(
                    m[:, j][None].contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for j in range(TAPS + 1)
            ]
        return self.shifts[rows]

    def __call__(self, x, e, history) -> ttnn.Tensor:
        """x: the residual as `row_tiles` [S * H_T] of R rows; e: [1, 1, 32, E] embedding rows.

        Returns the new residual as `row_tiles`, and writes the new convolution history in place.
        """
        S, H = self.streams, self.hidden
        rows = x.shape[3] // TILE
        xs = to_streams(x, S, H, rows)
        kv = ttnn.linear(e, self.kv, compute_kernel_config=HIFI3)
        keys = ttnn.reshape(
            ttnn.slice(kv, [0, 0, 0, 0], [1, 1, TILE, S * H]), [1, TILE, S, H]
        )
        keys = ttnn.permute(keys, [0, 2, 1, 3])
        value = ttnn.slice(kv, [0, 0, 0, S * H], [1, 1, TILE, S * H + H])
        kv.deallocate(True)
        key = ttnn.multiply(ttnn.rms_norm(keys, epsilon=self.eps), self.g_key)
        query = ttnn.multiply(ttnn.rms_norm(xs, epsilon=self.eps), self.g_query)
        dot = ttnn.sum(ttnn.multiply(key, query), dim=-1, keepdim=True)
        dot = ttnn.multiply(dot, H**-0.5)
        gate = ttnn.multiply(
            ttnn.sign(dot), ttnn.sqrt(ttnn.maximum(ttnn.abs(dot), 1e-6))
        )
        gated = ttnn.multiply(
            ttnn.repeat(value, ttnn.Shape([1, S, 1, 1])), ttnn.sigmoid(gate)
        )
        normed = ttnn.multiply(ttnn.rms_norm(gated, epsilon=self.eps), self.g_conv)
        seq = ttnn.concat([history, normed], dim=2)
        shift = self._shift(rows)
        conv = None
        for j in range(TAPS):
            tap = ttnn.multiply(
                ttnn.matmul(shift[j], seq, compute_kernel_config=HIFI3),
                self.taps[j],
            )
            conv = tap if conv is None else ttnn.add(conv, tap)
        ttnn.copy(ttnn.matmul(shift[TAPS], seq, compute_kernel_config=HIFI3), history)
        out = ttnn.add(xs, ttnn.add(gated, ttnn.silu(conv)))
        return from_streams(out, S, H, rows)


def to_streams(x, streams: int, hidden: int, rows: int) -> ttnn.Tensor:
    """`row_tiles` [S * H_T] of R rows -> [1, S, 32, H] tiles, zero below row R."""
    t = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
    if rows == 1:
        t = ttnn.reshape(t, [1, streams, 1, hidden])
    else:  # pages [S * H_T, 2 faces, R, 16]
        t = ttnn.reshape(t, [streams * hidden // TILE, 2, rows, 16])
        t = ttnn.permute(t, [2, 0, 1, 3])
        t = ttnn.permute(ttnn.reshape(t, [1, rows, streams, hidden]), [0, 2, 1, 3])
    t = ttnn.pad(t, [(0, 0), (0, 0), (0, TILE - rows), (0, 0)], 0.0)
    return ttnn.to_layout(t, ttnn.TILE_LAYOUT)


def from_streams(t, streams: int, hidden: int, rows: int) -> ttnn.Tensor:
    """Inverse of `to_streams`, into a new L1 `row_tiles` tensor."""
    t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
    t = ttnn.slice(t, [0, 0, 0, 0], [1, streams, rows, hidden])
    cols = streams * hidden // TILE
    if rows > 1:
        t = ttnn.reshape(ttnn.permute(t, [0, 2, 1, 3]), [rows, cols, 2, 16])
        t = ttnn.permute(t, [1, 2, 0, 3])
    t = ttnn.reshape(t, [1, 1, cols, TILE * rows])
    out = row_tiles(t.device(), cols, rows)
    ttnn.copy(t, out)
    return out
