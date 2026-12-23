"""The device inputs of Qwen4 steps and prefill passes, and the host side that writes them."""

from __future__ import annotations

import ctypes
import os
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.device import TILE
from tt_models.models.qwen4.attention import GRID, PrefillRows, rope_rows
from tt_models.models.qwen4.ops.hyper import to_row_tiles
from tt_models.models.qwen4.ops.qsa import GROUP, KEY_DIM
from tt_models.models.qwen4.ple import HostPLE

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from tt_models.models.qwen4.lanes import Lanes
    from tt_models.models.qwen4.ple_block import PleBlock

STEP_ROWS = (1, 2, 4, 8)  # tokens per lane of a step: tile heights
LANE_COUNTS = (1, 2, 4, 8)  # lanes of a step: L * T rows must fit a tile
# the rows of a prefill pass, padded to the next of these
PREFILL_ROWS = (128, 256, 512, 1024)
# positions past the sequence that a pass's padding may write
MARGIN = GRID + max(PREFILL_ROWS)
TRASH = 0  # the cache block that padding rows write, which no sequence uses


def step_configs(
    seqs: int, depth: int, target: Sequence[int] = STEP_ROWS
) -> list[tuple[int, int]]:
    """The (lanes, rows) of the target steps: one lane of any of `target` rows, and every
    lane count of `LANE_COUNTS` up to the model's lanes with `depth` + 1 rows per lane."""
    out = {(1, r) for r in target}
    for lanes in LANE_COUNTS[1:]:
        if lanes <= seqs and lanes * (depth + 1) <= TILE:
            out.add((lanes, depth + 1))
    return sorted(out)


@dataclass
class Step:
    """The device inputs of a step of L lanes of T rows each."""

    x: ttnn.Tensor  # the token embeddings, repeated over the streams, as `row_tiles`
    embed: ttnn.Tensor  # the token embeddings as [1, 1, 32, H] tiles (for the drafter)
    cur_pos: ttnn.Tensor  # int32 [L * T], -1 for inactive rows
    # (cos table, sin table, uint32 [1, L * T] rows)
    rope: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]
    # the indexer's cos and sin rows of the rows' positions
    idx_rope: tuple[ttnn.Tensor, ttnn.Tensor]
    # the indexer's cos and sin rows of the first positions of the rows' groups
    group_rope: tuple[ttnn.Tensor, ttnn.Tensor]
    page_table: ttnn.Tensor  # int32 [L * T, width]: the table of each row's lane
    # int32 [L, width]: each lane's table (`page_table` when T = 1)
    lane_table: ttnn.Tensor
    # GDN, per lane: how much of its last step continues, and whether it runs
    meta: ttnn.Tensor
    ple: ttnn.Tensor  # [1, 1, 32, E] n-gram embedding rows
    # PLE, per lane: the history after its last step (`keep_host`)
    ple_keep: ttnn.Tensor
    pick: ttnn.Tensor  # drafter: uint32 [1, 1, 1, 32], lane b's last kept row
    lanes: int
    rows: int  # per lane
    blocks: int  # cache blocks of a sequence
    tables: list[list[int]] | None = None  # the host value of `page_table`
    # the host values of the other inputs, so that a write of the same values can be skipped
    written: dict[str, list[int] | list[tuple[int, int, int, bool]]] = field(
        default_factory=dict
    )


@dataclass
class Prefill:
    """The device inputs of a prefill pass of T rows, the tokens from a position on."""

    active: int  # rows that hold tokens; the others pad T to a bucket
    mask: ttnn.Tensor  # [1, 1, T, 1]: 1 on the active rows
    # [1, 1, 32, T]: row i < 3 picks the i-th of the last three active rows
    tail: ttnn.Tensor
    ple: ttnn.Tensor  # [1, 1, T, E] n-gram rows
    rows: PrefillRows


def _lock(t: torch.Tensor):
    """Keep a host tensor in RAM: the decode loop reads it on the critical path, and a page that the
    kernel swapped out costs a disk read."""
    libc = ctypes.CDLL(None, use_errno=True)
    size = t.numel() * t.element_size()
    if libc.mlock(ctypes.c_void_p(t.data_ptr()), ctypes.c_size_t(size)) != 0:
        warnings.warn(f"mlock: {os.strerror(ctypes.get_errno())}", stacklevel=2)


class StepInputs:
    """Writes the inputs of steps and prefill passes from the host's tables and the lanes."""

    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        cfg: Qwen4ExpTextConfig,
        snapshot: Path,
        embeddings: torch.Tensor,
        lanes: Lanes,
        ple_block: PleBlock | None,
        max_seq_len: int,
        block_size: int,
    ):
        self.mesh = mesh
        self.cfg = cfg
        self.lanes = lanes
        self.ple_block = ple_block
        self.max_seq_len = max_seq_len
        self.hidden, self.streams = cfg.hidden_size, cfg.hc_count
        # host RAM: a mapped table would fault on the first use of a token
        self.embeddings = embeddings.clone()
        _lock(self.embeddings)
        self.embedding_rows = self.embeddings.view(torch.uint16).numpy()
        self.ple_table = HostPLE(snapshot)
        self.buffers: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}
        self.rope_tables: dict[int, list[torch.Tensor]] = {}  # see `rope_rows`
        # A table row covers a pass's padding past the sequence; chunked SDPA reads table rows of
        # a multiple of 32 bytes.
        blocks = -(-(max_seq_len + MARGIN) // block_size)
        self.table_width = blocks + (-blocks % 8)
        self.seq_blocks = -(-max_seq_len // block_size)

    def put(
        self,
        t: torch.Tensor,
        layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT,
        dtype: ttnn.DataType = ttnn.bfloat16,
        memory: ttnn.MemoryConfig | None = None,
    ):
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=memory or ttnn.DRAM_MEMORY_CONFIG,
        )

    def write(
        self,
        t: ttnn.Tensor,
        value: torch.Tensor,
        dtype: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT,
    ):
        ttnn.copy_host_to_device_tensor(self._host(value, dtype, layout), t)

    def _host(
        self,
        value: torch.Tensor,
        dtype: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT,
    ):
        return ttnn.from_torch(
            value,
            dtype=dtype,
            layout=layout,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _ints(
        self,
        t: ttnn.Tensor,
        values: list[int] | list[list[int]],
        dtype: ttnn.DataType = ttnn.int32,
    ):
        value = torch.tensor(values, dtype=torch.int32).reshape(tuple(t.shape))
        self.write(t, value, dtype)

    def new_step(self, lanes: int, rows: int) -> Step:
        """Device inputs of a step of `lanes` lanes of `rows` tokens each."""
        assert rows in STEP_ROWS
        assert lanes * rows <= TILE
        n = lanes * rows

        def zeros(
            shape: tuple[int, ...],
            dtype: ttnn.DataType = ttnn.bfloat16,
            layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT,
        ):
            return self.put(torch.zeros(shape), layout, dtype)

        ints, tile = ttnn.int32, ttnn.TILE_LAYOUT
        S = self.streams
        page_table = zeros((n, self.table_width), ints)
        return Step(
            x=zeros((1, 1, S * self.hidden // TILE, TILE * n)),
            embed=zeros((1, 1, TILE, self.hidden), layout=tile),
            cur_pos=zeros((n,), ints),
            # the rows' cos and sin rows, which `load_positions` writes, and their table rows
            rope=(
                zeros((1, 1, TILE, self.cfg.head_dim)),
                zeros((1, 1, TILE, self.cfg.head_dim)),
                self.put(
                    torch.arange(n, dtype=torch.int32).reshape(1, n),
                    dtype=ttnn.uint32,
                ),
            ),
            page_table=page_table,
            lane_table=page_table
            if rows == 1
            else zeros((lanes, self.table_width), ints),
            meta=zeros((1, 1, lanes, 8), ttnn.uint32),
            ple=zeros((1, 1, TILE, self.cfg.ple_embed_dim or 0), layout=tile),
            ple_keep=zeros((lanes, S, TILE, 2 * TILE), layout=tile),
            pick=self.put(
                torch.zeros(1, 1, 1, TILE, dtype=torch.int32), dtype=ttnn.uint32
            ),
            idx_rope=(zeros((1, 1, TILE, KEY_DIM)), zeros((1, 1, TILE, KEY_DIM))),
            group_rope=(zeros((1, 1, TILE, KEY_DIM)), zeros((1, 1, TILE, KEY_DIM))),
            lanes=lanes,
            rows=rows,
            blocks=self.seq_blocks,
        )

    def ple_rows(
        self, tokens: list[int], before: tuple[int, ...] = (), lane: int = 0
    ) -> torch.Tensor:
        """The n-gram rows [R, E] of `tokens`, which follow the lane's tokens and `before`."""
        committed = self.lanes[lane].tokens
        history = (
            [self.cfg.eos_token_id] * 2 + committed[-2:].tolist() + list(before)
        )[-2:]
        return self.ple_table.lookup(
            torch.tensor(tokens)[None], torch.tensor([history])
        )[0]

    def _buffer(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        """A reused BF16 host buffer: fresh allocations of this size cost page faults."""
        key = (name, shape)
        if key not in self.buffers:
            self.buffers[key] = torch.zeros(shape, dtype=torch.bfloat16)
        return self.buffers[key]

    def rope_rows(
        self, positions: list[int], dim: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The cos and sin rows of the positions as a step's [1, 1, 32, dim] tables (by default of
        the attention heads)."""
        dim = dim or self.cfg.head_dim
        if dim not in self.rope_tables:  # every position's rows, made once
            every = torch.arange(self.max_seq_len + MARGIN)
            self.rope_tables[dim] = [
                t.to(torch.bfloat16) for t in rope_rows(self.cfg, every, dim)
            ]
        at = torch.tensor(positions)
        out: list[torch.Tensor] = []
        for table in self.rope_tables[dim]:
            rows = self._buffer(f"rope{dim}.{len(out)}", (1, 1, TILE, dim))
            rows[0, 0, : len(positions)] = table[at]
            out.append(rows)
        return out[0], out[1]

    def table(self, lane: int) -> list[int]:
        table = self.lanes[lane].table[: self.table_width]
        return table + [TRASH] * (self.table_width - len(table))

    def load_positions(self, step: Step, spans: dict[int, tuple[int, int]]):
        """Write the positions of a step whose lane b runs `spans[b]` = (first position, active
        rows): first, first + 1, ... They do not depend on the tokens, so the host writes them while
        the graph before the step runs (see `run`). The other rows are inactive: they write no cache
        and route to no expert. Inputs that already hold their values are not written again."""
        T = step.rows
        rope: list[int] = []
        pos: list[int] = []
        for b in range(step.lanes):
            first, active = spans.get(b, (0, 0))
            assert first + active <= self.max_seq_len
            for t in range(T):
                p = min(first + t, self.max_seq_len - 1)
                rope.append(p)
                pos.append(p if t < active else -1)
        if step.written.get("pos") != pos:
            self._ints(step.cur_pos, pos)
            step.written["pos"] = pos
        if step.written.get("rope") != rope:
            for t, rows in zip(step.rope[:2], self.rope_rows(rope), strict=True):
                self.write(t, rows)
            groups = [p // GROUP * GROUP for p in rope]
            for tables, at in ((step.idx_rope, rope), (step.group_rope, groups)):
                for t, rows in zip(tables, self.rope_rows(at, KEY_DIM), strict=True):
                    self.write(t, rows)
            step.written["rope"] = rope
        tables = [self.table(b) for b in range(step.lanes)]
        if tables != step.tables:
            self._ints(step.page_table, [t for t in tables for _ in range(T)])
            if T > 1:
                self._ints(step.lane_table, tables)
            step.tables = tables

    def load_state(self, step: Step, running: set[int]):
        """Write how much of each lane's last target step continues: the lanes in `running` run
        the step, the others keep their states."""
        state = [
            (s.keep, s.last_rows, s.ple_where, b in running)
            for b, s in enumerate(self.lanes.lanes[: step.lanes])
        ]
        if step.written.get("state") == state:
            return
        meta = [
            [keep, max(rows, 1), active, 0, 0, 0, 0, 0]
            for keep, rows, _, active in state
        ]
        self._ints(step.meta, meta, ttnn.uint32)
        if self.ple_block is not None:
            keeps = [(k if active else None, rows, at) for k, rows, at, active in state]
            value = self.ple_block.keep_host(keeps)
            self.write(step.ple_keep, value, layout=ttnn.TILE_LAYOUT)
        step.written["state"] = state

    def load_tokens(self, step: Step, tokens: list[int], target: bool = True):
        """Write the embeddings of the step's rows: the target's input, or the drafter's."""
        assert len(tokens) == step.lanes * step.rows
        # numpy: a torch gather wakes its thread pool, which costs more than the gather
        emb = torch.from_numpy(self.embedding_rows[tokens]).view(torch.bfloat16)
        if not target:
            embed = self._buffer("embed", (1, 1, TILE, self.hidden))
            embed[0, 0, : len(tokens)] = emb
            self.write(step.embed, embed, layout=ttnn.TILE_LAYOUT)
            return
        self.write(step.x, to_row_tiles(emb.repeat(1, self.streams)))

    def load_ple(self, step: Step, ple: torch.Tensor):
        """Write the n-gram rows [L * T, E] of a target step."""
        e = self._buffer("ple", (1, 1, TILE, self.cfg.ple_embed_dim or 0))
        e[0, 0, : len(ple)] = ple
        self.write(step.ple, e, layout=ttnn.TILE_LAYOUT)

    def load_pick(self, step: Step, rows: dict[int, int]):
        """Write the drafter's pick: lane b drafts from row `rows[b]` of the step."""
        m = torch.zeros(1, 1, 1, TILE, dtype=torch.int32)
        for b, r in rows.items():
            m[..., b] = r
        self.write(step.pick, m, dtype=ttnn.uint32)

    def load_step(self, step: Step, target: bool = True):
        """Valid inputs: every lane runs from position 0."""
        n = step.lanes * step.rows
        spans = dict.fromkeys(range(step.lanes), (0, step.rows))
        self.load_positions(step, spans)
        if target:
            self.load_state(step, set(spans))
            self.load_ple(step, self.ple_rows([0] * n))
        self.load_tokens(step, [0] * n, target)

    def prefill_embeddings(self, tokens: list[int], size: int, streams: int = 1):
        """The embeddings [1, streams, size, H] of `tokens`, padded with zero rows."""
        out = torch.zeros(1, 1, size, self.hidden, dtype=torch.bfloat16)
        rows = torch.from_numpy(self.embedding_rows[tokens]).view(torch.bfloat16)
        out[0, 0, : len(tokens)] = rows
        out = out.expand(1, streams, size, self.hidden).contiguous()
        return self.put(out, ttnn.TILE_LAYOUT)

    def prefill(self, lane: int, rows: list[int]) -> tuple[ttnn.Tensor, Prefill]:
        """The residual streams and the other inputs of a pass of `rows`, the tokens of a lane
        from its position on."""
        first, n = self.lanes[lane].position, len(rows)
        T = next((t for t in PREFILL_ROWS if t >= n), -(-n // TILE) * TILE)
        assert first + T <= self.max_seq_len + MARGIN - GRID
        x = self.prefill_embeddings(rows, T, self.streams)
        ple = torch.zeros(1, 1, T, self.cfg.ple_embed_dim or 0)
        ple[0, 0, :n] = self.ple_rows(rows, lane=lane)
        mask = torch.zeros(1, 1, T, 1)
        mask[0, 0, :n] = 1.0
        attention = self.prefill_rows(lane, first, n, T)
        tail = torch.zeros(1, 1, TILE, T)
        for i in range(3):
            tail[0, 0, i, n - 3 + i] = 1.0
        mask, tail, ple = (self.put(t, ttnn.TILE_LAYOUT) for t in (mask, tail, ple))
        return x, Prefill(n, mask, tail, ple, attention)

    def prefill_rows(self, lane: int, first: int, n: int, size: int) -> PrefillRows:
        """The attention inputs of a pass of n rows from `first` in `size` rows."""

        def put(
            t: torch.Tensor,
            dtype: ttnn.DataType = ttnn.bfloat16,
            layout: ttnn.Layout = ttnn.TILE_LAYOUT,
        ):
            return self.put(t, layout, dtype)

        def ints(values: Sequence[int]):
            return put(
                torch.tensor([values], dtype=torch.int32),
                ttnn.int32,
                ttnn.ROW_MAJOR_LAYOUT,
            )

        lead = first % GRID
        dim = self.cfg.head_dim
        cos, sin = (
            put(t.reshape(1, 1, size, dim))
            for t in rope_rows(self.cfg, torch.arange(first, first + size), dim)
        )
        table = self.table(lane)
        return PrefillRows(
            first=first,
            lead=lead,
            cos=cos,
            sin=sin,
            page_table=ints(table),
            start=put(
                torch.tensor([first - lead], dtype=torch.int32),
                ttnn.int32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            count=n,
            blocks=table,
        )
