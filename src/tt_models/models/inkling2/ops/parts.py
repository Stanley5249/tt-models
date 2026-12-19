"""Where the rows of a pass belong."""

from collections.abc import Sequence
from typing import NamedTuple

import torch

TILE = 32
RECORD = 16  # words of a record in kernels/rows.hpp


class Span(NamedTuple):
    """Consecutive positions of one sequence, in consecutive rows of a pass."""

    lane: int
    start: int
    count: int  # 0 for an idle lane
    row: int
    resume: int = (
        -1
    )  # the snapshot to read earlier convolution inputs from, not the lane's
    save: int = -1  # the snapshot to fill with the inputs before position `save_at`
    save_at: int = 0


class Part(NamedTuple):
    """Rows of a span that one unit of the attention handles (see kernels/rows.hpp)."""

    lane: int
    position: int  # tile row of the sequence that holds the first row
    tile: int  # tile row of the pass
    first: int  # first row in that tile
    to: int  # place of the first row in the sequence's tile
    count: int
    start: int  # of the span
    end: int
    resume: int
    save: int
    save_at: int


def prefill_parts(span: Span, tiles: int = 0) -> list[Part]:
    """The parts of a pass whose row 0 is at position start // 32 * 32: one per tile row.

    Idle ones fill up a pass of `tiles` tile rows.
    """
    start, end = span.start, span.start + span.count
    assert span.row == start % TILE
    base = start // TILE
    last = -(-end // TILE)
    parts = [
        Part(
            span.lane,
            tile,
            tile - base,
            first := max(start - tile * TILE, 0),
            first,
            min(end - tile * TILE, TILE) - first,
            start,
            end,
            span.resume,
            span.save if tile == base else -1,
            span.save_at,
        )
        for tile in range(base, last)
    ]
    idle = range(last, base + tiles)
    return parts + [
        Part(span.lane, tile, tile - base, 0, 0, 0, start, end, -1, -1, 0)
        for tile in idle
    ]


def step_parts(spans: Sequence[Span]) -> list[Part]:
    """The parts of a decode step of one tile row: one per lane, even across tiles of the sequence."""
    return [
        Part(
            s.lane,
            s.start // TILE,
            s.row // TILE,
            s.row % TILE,
            s.start % TILE,
            s.count,
            s.start,
            s.start + s.count,
            s.resume,
            s.save,
            s.save_at,
        )
        for s in spans
    ]


def parts_page(parts: Sequence[Part]) -> torch.Tensor:
    """The records as one row-major uint32 page."""
    rows = [[*part, *[0] * (RECORD - len(part))] for part in parts]
    return torch.tensor(rows, dtype=torch.int32).reshape(1, 1, 1, -1)
