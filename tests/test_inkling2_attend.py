"""Device check of Inkling's relative attention against the definition."""

from itertools import pairwise

import pytest
import torch
import ttnn

from tt_models.models.inkling2.ops.attend import (
    BLOCK,
    KV,
    Cache,
    Columns,
    attend,
    attend_rows,
    distance_table,
    store,
)
from tt_models.models.inkling2.ops.parts import (
    Span,
    parts_page,
    prefill_parts,
    step_parts,
)
from tt_models.models.inkling2.ops.rows import pack_rows, unpack_rows

pytestmark = pytest.mark.device
HEADS, SHARED, DIM, D_REL = 2, 3, 128, 16
PASS = 256


def expected(
    q: torch.Tensor,
    r: torch.Tensor,
    sink: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    *,
    local: bool,
) -> torch.Tensor:
    """The attention of whole sequences: q [QH, T, D], k and v [KH, T, D]."""
    tokens = q.shape[1]
    k, v = (t.repeat_interleave(SHARED, 0) for t in (k, v))
    distance = torch.arange(tokens)[:, None] - torch.arange(tokens)
    near = (distance >= 0) & (distance < bias.shape[1])
    rel = (r @ bias).gather(
        2, distance.clamp(0, bias.shape[1] - 1).expand(q.shape[0], -1, -1)
    )
    scores = q @ k.transpose(1, 2) + rel * near
    scores = scores.masked_fill(~near if local else distance < 0, -torch.inf)
    both = torch.cat([scores, sink[..., None]], -1).softmax(-1)
    return both[..., :-1] @ v


def rows(x: torch.Tensor, span: Span, size: int) -> torch.Tensor:
    """The rows of a pass [1, N, size, D] from x [N, T, D], with noise where no token is."""
    out = torch.randn(1, x.shape[0], size, x.shape[2]) * 9
    out[0, :, span.row : span.row + span.count] = x[
        :, span.start : span.start + span.count
    ]
    return out


def passes_of(tokens: int) -> list[tuple[int, int, int]]:
    """(start, end, step rows): prefill passes of whole and of partial tiles, then steps that overlap."""
    ends = [PASS, 2 * PASS, 3 * PASS - 45, 4 * PASS - 50, 1200, 1440, tokens - 90]
    out = [(a, b, 0) for a, b in pairwise([0, *ends])]
    at = ends[-1]
    while at < tokens:
        for rows, kept in ((8, 3), (8, 8), (1, 1), (4, 2), (8, 1)):
            if at < tokens:
                out.append((at, min(at + rows, tokens), rows))
                at += kept
    return out


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize(("lanes", "short"), [(1, 0), (4, 0), (1, 1), (2, 1)])
def test_attend(mesh: ttnn.MeshDevice, local: bool, lanes: int, short: int):
    """Passes of a sequence that outgrows the window, in the last lane, with scattered blocks."""
    g = torch.Generator().manual_seed(1)
    tokens, lane = 6 * PASS, lanes - 1

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    q = torch.nn.functional.normalize(rand(HEADS * SHARED, tokens, DIM), dim=-1) * 2
    k = torch.nn.functional.normalize(rand(HEADS, tokens, DIM), dim=-1) * 22
    q = q + k.repeat_interleave(SHARED, 0).roll(300, 1) / 22  # something to find
    r, v = rand(HEADS * SHARED, tokens, D_REL), rand(HEADS, tokens, DIM)
    bias, sink = rand(D_REL, 1024) / 4, rand(HEADS * SHARED, tokens) * 3 + 5
    want = expected(q, r, sink, k, v, bias, local=local)

    def put(
        x: torch.Tensor,
        dtype: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            x,
            dtype=dtype,
            layout=layout,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    table = put(distance_table(bias, local=local)[None, None], KV)
    blocks = tokens // BLOCK
    empty = torch.full([blocks + 1, HEADS, BLOCK, DIM], 1e4)
    cache = Cache(put(empty, KV), put(empty, KV), 1, local)
    tables = torch.zeros(1, 1, 2 * lanes, blocks + 3, dtype=torch.int32)
    tables[0, 0, lanes + lane, :blocks] = 1 + torch.randperm(blocks, generator=g)
    pages = put(tables, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    got = torch.zeros_like(want)
    for start, end, step in passes_of(tokens):
        row = lane * 8 if step else start % 32
        span = Span(lane, start, end - start, row)
        if step:
            idle = [Span(b, 0, 0, b * 8) for b in range(lane)]
            parts, size = step_parts([*idle, span]), 32
        else:
            parts, size = prefill_parts(span), -(-(row + end - start) // 32) * 32

        pad = torch.zeros(HEADS * SHARED, tokens, 32 - D_REL)
        page = put(parts_page(parts), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        store(
            cache,
            put(rows(k, span, size), KV),
            put(rows(v, span, size), KV),
            page,
            pages,
            lanes,
        )
        if step and short:
            # the op of the decode step, whose tiles have the live rows only
            high, n = lanes * 8, HEADS * SHARED
            at = Columns(n, HEADS, DIM // 32, 0, 0, 0, 4 * n, 0, 0, 0, 0)

            def wide(x: torch.Tensor, high: int = high) -> torch.Tensor:
                return x[0, :, :high].transpose(0, 1).flatten(1)

            gates = rand(high, n * DIM)
            parts_of = [
                torch.cat([wide(rows(x, span, size)) for x in xs], 1)
                for xs in (
                    (q, torch.cat([r, pad], -1)),
                    (sink[..., None].expand(-1, -1, 32),),
                )
            ]
            prepared = put(pack_rows(parts_of[0]), layout=ttnn.ROW_MAJOR_LAYOUT)
            others = torch.cat([gates, parts_of[1]], 1)
            projections = put(pack_rows(others), layout=ttnn.ROW_MAJOR_LAYOUT)
            out = attend_rows(
                prepared, projections, at, cache, table, page, pages, lanes, step
            )
            host = unpack_rows(ttnn.to_torch(ttnn.get_device_tensors(out)[1]).float())
            host = (host / gates.sigmoid()).view(high, n, DIM).transpose(0, 1)
            got[:, start:end] = host[:, row : row + end - start]
            continue
        out = attend(
            put(rows(q, span, size)),
            put(rows(torch.cat([r, pad], -1), span, size)),
            put(rows(sink[..., None], span, size)),
            cache,
            table,
            page,
            pages,
            lanes,
            step or None,
        )
        host = ttnn.to_torch(ttnn.get_device_tensors(out)[1]).float()[0]
        got[:, start:end] = host[:, row : row + end - start]
    error = (got - want).norm(dim=-1) / want.norm(dim=-1)
    # Rounding to the formats alone gives 0.0075 and 0.093.
    assert error.median() < 0.01
    assert error.max() < 0.12
