"""Qwen4's PLE block: hashed n-gram features added to every residual stream.

The host hashes the tokens and gathers their n-gram embedding rows (see `HostPLE`); this block takes
them as a [1, 1, 32, E] tile tensor. Both chips compute the whole block on replicated weights, so the
residual streams stay replicated.

    key_s = norm_key(key_proj(e))_s, value = value_proj(e), query_s = norm_query(x)_s
    gate_s = signed_sqrt(key_s . query_s / sqrt(H)), gated_s = sigmoid(gate_s) * value
    x_s += gated_s + silu(dilated_conv(norm_conv(gated)_s))

The convolution has 4 taps at a dilation of 3, so it keeps the last 9 inputs. Its taps and the shift
of its history are 0/1 matmuls over [history; this step], in tiles of 32 rows. The state keeps the
inputs of the last step as well, so that the next step can drop its rejected draft rows.

Decode uses TTNN ops on [1, S, 32, H] tiles (streams in dim 1, tokens in the rows) and converts the
residual from and to `row_tiles`; prefill takes [1, S, T, H] rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.device import HIFI3, TILE, WeightLoader
from tt_models.common.ops.program import grid_cores, row_tiles
from tt_models.models.qwen4.ops.kv_cache import shift_rows

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from tt_models.models.qwen4.checkpoint import Weights


TAPS = 4
DILATION = 3
HISTORY = (TAPS - 1) * DILATION  # inputs the convolution keeps
PARKED = 16  # where the state of a lane that skipped a step keeps its last step's rows


def _at(i: int) -> int:
    """Sequence index -> row of the [history; step] tiles."""
    return i if i < HISTORY else TILE + i - HISTORY


def tap_matrices(rows: int) -> torch.Tensor:
    """[TAPS, 32, 64] 0/1 matrices over [history (rows 0..8); this step (rows 32..)]: tap j of
    output row r reads input r + 3j of the sequence."""
    m = torch.zeros(TAPS, TILE, 2 * TILE)
    for j in range(TAPS):
        for r in range(rows):
            m[j, r, _at(r + DILATION * j)] = 1.0
    return m


def keep_matrix(keep: int | None, rows: int = 0, where: int = TILE) -> torch.Tensor:
    """[32, 64]: from a state whose last step's `rows` rows start at row `where`, the history
    after the first `keep` of them in rows 0..8. A lane that does not run (`keep` None) keeps its
    history and moves the rows of its last step to row 16, out of the way of this step's rows."""
    m = torch.zeros(TILE, 2 * TILE)
    if keep is None:
        for i in range(HISTORY):
            m[i, i] = 1.0
        for r in range(rows):
            m[PARKED + r, where + r] = 1.0
        return m
    for i in range(HISTORY):
        j = keep + i
        m[i, j if j < HISTORY else where + j - HISTORY] = 1.0
    return m


class PleBlock:
    def __init__(
        self,
        loader: WeightLoader,
        weights: Weights,
        cfg: Qwen4ExpTextConfig,
        layer: str,
        key: str,
    ):
        self.mesh = loader.mesh
        self.streams = cfg.hc_count
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        S, H = self.streams, self.hidden
        p = layer + "ple."

        def get(name: str):
            return weights.tensor(p + name)

        def kv():  # [E, S * H + H]: the keys of the streams, then the value
            return torch.cat([get("key_proj.weight"), get("value_proj.weight")]).T

        self.kv = loader.put(f"{key}.ple_kv", kv, ttnn.bfloat8_b)

        def streams(t: torch.Tensor):  # [S * H] -> [1, S, 1, H]
            return t.float().reshape(1, S, 1, H)

        def rep(
            name: str,
            build: Callable[[], torch.Tensor],
            dtype: ttnn.DataType = ttnn.bfloat16,
        ):
            return loader.put(f"{key}.ple_{name}", build, dtype)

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
        """The convolution state: [history (rows 0..8); the last step (rows 32..)]."""
        return self._put(torch.zeros(1, self.streams, 2 * TILE, self.hidden))

    def _put(self, t: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def keep_host(self, keeps: list[tuple[int | None, int, int]]) -> torch.Tensor:
        """The host value of the `keep` input of a step: per lane the `keep_matrix` arguments."""
        m = torch.stack([keep_matrix(*k) for k in keeps])[:, None]
        return m.expand(-1, self.streams, -1, -1).contiguous()

    def _taps(self, rows: int, lanes: int = 1) -> list[ttnn.Tensor]:
        key = (rows, lanes)
        if key not in self.shifts:
            m = tap_matrices(rows)[:, None, None].expand(
                -1, lanes, self.streams, -1, -1
            )
            self.shifts[key] = [self._put(t.contiguous()) for t in m]
        return self.shifts[key]

    def __call__(
        self,
        x: ttnn.Tensor,
        e: ttnn.Tensor,
        states: list[ttnn.Tensor],
        keep: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """x: the residual as `row_tiles` [S * H_T] of L * T rows, T consecutive rows per lane;
        e: [1, 1, 32, E] their n-gram rows. states: the `history` of each of the L lanes; keep:
        `keep_host` of the lanes.

        Returns the new residual as `row_tiles`, and updates the states in place.
        """
        S, H = self.streams, self.hidden
        rows = x.shape[3] // TILE
        lanes = len(states)
        T = rows // lanes
        xs = to_lanes(to_streams(x, S, H, rows), lanes, T)  # [L, S, 32, H]
        kv = ttnn.linear(e, self.kv, compute_kernel_config=HIFI3)
        keys = ttnn.reshape(
            ttnn.slice(kv, [0, 0, 0, 0], [1, 1, TILE, S * H]), [1, TILE, S, H]
        )
        keys = to_lanes(ttnn.permute(keys, [0, 2, 1, 3]), lanes, T)
        value = to_lanes(
            ttnn.slice(kv, [0, 0, 0, S * H], [1, 1, TILE, S * H + H]), lanes, T
        )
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
        state = states[0] if lanes == 1 else ttnn.concat(states, dim=0)
        history = ttnn.matmul(keep, state, compute_kernel_config=HIFI3)
        seq = ttnn.concat([history, normed], dim=2)
        conv = None
        for tap_matrix, tap in zip(self._taps(T, lanes), self.taps):
            t = ttnn.multiply(
                ttnn.matmul(tap_matrix, seq, compute_kernel_config=HIFI3), tap
            )
            conv = t if conv is None else ttnn.add(conv, t)
        if lanes == 1:
            ttnn.copy(seq, states[0])
        else:
            for b, dst in enumerate(states):
                ttnn.copy(ttnn.slice(seq, [b, 0, 0, 0], [b + 1, S, 2 * TILE, H]), dst)
        out = ttnn.add(xs, ttnn.add(gated, ttnn.silu(conv)))
        return from_streams(from_lanes(out, lanes, T), S, H, rows)

    def prefill(
        self, x: ttnn.Tensor, e: ttnn.Tensor, state: ttnn.Tensor, active: int
    ) -> ttnn.Tensor:
        """x: the residual [1, S, T, H] of T rows, of which the first `active` continue the sequence
        after the state's history (rows 0..8, see `history`); e: their n-gram rows [1, 1, T, E].

        Returns the new residual, added to x in place, and leaves the history after the active
        rows in the state.
        """
        S, H = self.streams, self.hidden
        T = x.shape[2]
        rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        # the key of each stream and the value by columns of the weight, [1, 1, T, H] each
        E = self.kv.shape[-2]
        parts = []
        for s in range(S + 1):
            w = ttnn.slice(self.kv, [0, s * H], [E, (s + 1) * H])
            parts.append(ttnn.linear(e, w, compute_kernel_config=HIFI3))
            w.deallocate(True)
        value = parts.pop()
        keys = ttnn.concat(parts, dim=1)
        for part in parts:
            part.deallocate(True)
        key = ttnn.rms_norm(keys, epsilon=self.eps)
        keys.deallocate(True)
        ttnn.multiply_(key, self.g_key)
        query = ttnn.rms_norm(x, epsilon=self.eps)
        ttnn.multiply_(query, self.g_query)
        ttnn.multiply_(key, query)
        query.deallocate(True)
        dot = ttnn.sum(key, dim=-1, keepdim=True)
        key.deallocate(True)
        dot = ttnn.multiply(dot, H**-0.5)
        gate = ttnn.multiply(
            ttnn.sign(dot), ttnn.sqrt(ttnn.maximum(ttnn.abs(dot), 1e-6))
        )
        gated = ttnn.multiply(value, ttnn.sigmoid(gate))  # [1, S, T, H]
        value.deallocate(True)
        normed = ttnn.rms_norm(gated, epsilon=self.eps)
        ttnn.multiply_(normed, self.g_conv)
        # the residual's terms collect in x, so a pass holds few [1, S, T, H] tensors at once
        out = ttnn.add_(x, gated)
        gated.deallocate(True)
        history = ttnn.to_layout(
            ttnn.slice(state, [0, 0, 0, 0], [1, S, HISTORY, H]), rm
        )
        flat = ttnn.to_layout(normed, rm)
        normed.deallocate(True)
        seq = ttnn.concat([history, flat], dim=2)  # [1, S, 9 + T, H]
        history.deallocate(True)
        flat.deallocate(True)
        # one stream at a time, so the windows of a tap are [1, 1, T, H]
        # the new history, by an op whose program does not depend on `active`
        last = shift_rows(grid_cores(seq.device()), seq, 2 * TILE, active, 0, HISTORY)
        parts = []
        for s in range(S):
            conv = None
            for j, tap in enumerate(self.taps):
                first = DILATION * j
                rows = ttnn.slice(seq, [0, s, first, 0], [1, s + 1, first + T, H])
                window = ttnn.to_layout(rows, tile)
                rows.deallocate(True)
                ttnn.multiply_(
                    window, ttnn.slice(tap, [0, s, 0, 0], [1, s + 1, tap.shape[2], H])
                )
                if conv is None:
                    conv = window
                else:
                    ttnn.add_(conv, window)
                    window.deallocate(True)
            assert conv is not None
            parts.append(conv)
        seq.deallocate(True)
        conv = ttnn.concat(parts, dim=1)
        for part in parts:
            part.deallocate(True)
        ttnn.copy(ttnn.to_layout(last, tile), state)
        last.deallocate(True)
        ttnn.silu(conv, output_tensor=conv)
        ttnn.add_(out, conv)
        conv.deallocate(True)
        return out


def to_lanes(t: ttnn.Tensor, lanes: int, rows: int) -> ttnn.Tensor:
    """[1, C, 32, W] tiles of L * T rows -> [L, C, 32, W], lane b's rows first in its tile."""
    if lanes == 1:
        return t
    C, W = t.shape[1], t.shape[3]
    t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
    t = ttnn.slice(t, [0, 0, 0, 0], [1, C, lanes * rows, W])
    t = ttnn.permute(ttnn.reshape(t, [C, lanes, rows, W]), [1, 0, 2, 3])
    t = ttnn.pad(t, [(0, 0), (0, 0), (0, TILE - rows), (0, 0)], 0.0)
    return ttnn.to_layout(t, ttnn.TILE_LAYOUT)


def from_lanes(t: ttnn.Tensor, lanes: int, rows: int) -> ttnn.Tensor:
    """Inverse of `to_lanes`."""
    if lanes == 1:
        return t
    C, W = t.shape[1], t.shape[3]
    t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
    t = ttnn.slice(t, [0, 0, 0, 0], [lanes, C, rows, W])
    t = ttnn.reshape(ttnn.permute(t, [1, 0, 2, 3]), [1, C, lanes * rows, W])
    t = ttnn.pad(t, [(0, 0), (0, 0), (0, TILE - lanes * rows), (0, 0)], 0.0)
    return ttnn.to_layout(t, ttnn.TILE_LAYOUT)


def to_streams(x: ttnn.Tensor, streams: int, hidden: int, rows: int) -> ttnn.Tensor:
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


def from_streams(t: ttnn.Tensor, streams: int, hidden: int, rows: int) -> ttnn.Tensor:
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
