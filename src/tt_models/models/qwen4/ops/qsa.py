"""Device programs of Qwen4's QSA (query-sparse attention).

The indexer of an attention layer keeps one key per group of four tokens: the mean of the group's raw keys,
normalized and rotated at the group's first position. A query scores every complete group before it and attends
to the tokens of the `TOPK` best groups and of its own, incomplete group.

The keys live in a paged cache next to the KV cache, with the same page tables. Cache block b (positions
64 i .. 64 i + 63 of a sequence whose table entry i is b) holds the keys of its 16 groups in half of the [32, 128]
tile row b // 2: rows 0-15 (the upper two faces of each tile) if b is even, else rows 16-31. Each lane keeps the raw
keys of its positions p in rows 16 + p % 16 of a ring [1, 1, 32, 128] of its own, which holds the raw keys of an
incomplete group until it completes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.ops.norm import f32_bits
from tt_models.common.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    compute_config,
    core_set,
    grid_cores,
    tile_rows,
)
from tt_models.common.ops.program import kernel as shared_kernel
from tt_models.models.qwen4.ops import kernel
from tt_models.models.qwen4.ops.kv_cache import FORMATS

if TYPE_CHECKING:
    from tt_models.common.ops.placement import Placement


TILE = 32
GROUP = 4  # tokens per indexer key
TOPK = 512  # groups a query attends to
SLOTS = 16  # groups per cache block of 64 positions
KEY_DIM = 128


def cache_blocks(blocks: int) -> int:
    """The tile rows of an indexer cache of `blocks` blocks."""
    return -(-blocks // 2)


def cache_row(block: int, group: int) -> int:
    """The cache row of a block's group (`write_rows`)."""
    return (block // 2) * TILE + (block % 2) * SLOTS + group


def seg_ints(topk: int = TOPK) -> int:
    """Ints per core segment of a `select` row: its count, then its group ids, to 32 bytes."""
    return -(-(topk + 1) // 8) * 8


def score_pages(rows: int, blocks: int) -> list[int]:
    """The shape of the decode scores of `rows` rows over `blocks` cache blocks of their lane:
    fp32 row-major pages of 16 blocks of 16 groups, block i of row r the (r * blocks + i)-th."""
    return [-(-rows * blocks // 16), 16 * SLOTS]


def _align32(size: int) -> int:
    return -(-size // 32) * 32


def select(
    mesh: ttnn.MeshDevice,
    cores: list[ttnn.CoreCoord],
    scores: ttnn.Tensor,
    pos: ttnn.Tensor,
    sel: ttnn.Tensor,
    rows: int,
    blocks: int,
    topk: int = TOPK,
    first_row: int = 0,
):
    """Per row r of `first_row` .. + `rows` of `scores` (`score_pages`, see qsa_select.cpp), the
    `topk` best visible groups into row r of `sel` (int32 [rows, C * seg_ints]). Every row gets
    C = len(cores) // rows cores; with more rows than cores, up to twice as many, each core runs
    two rows, one on each data-movement processor."""
    per_row = max(1, len(cores) // rows)
    assert rows <= 2 * len(cores)
    assert sel.shape[-1] == per_row * seg_ints(topk)
    keys = -(-blocks // per_row) * SLOTS
    pos_bytes = pos.shape[-1] * 4
    first = min(rows, len(cores))  # rows on the first processor
    where = core_set(cores[: per_row * first])
    ct = [topk, per_row, seg_ints(topk), SLOTS] + accessor_args(scores, pos, sel)
    sizes = [blocks, pos_bytes, keys]
    addr = [t.buffer_address() for t in (scores, pos, sel)]
    rt: dict[ttnn.CoreCoord, list[int]] = {}
    rt2: dict[ttnn.CoreCoord, list[int]] = {}
    for r in range(rows):
        if r >= first:  # a second row of a core, which has no other cores
            n = mesh.worker_core_from_logical_core(cores[r - first])
            row = first_row + r
            rt2[cores[r - first]] = addr + [row, 0, n.x, n.y] + sizes + [n.x, n.y]
            continue
        group = cores[r * per_row : (r + 1) * per_row]
        lead = mesh.worker_core_from_logical_core(group[0])
        coords: list[int] = []
        for c in group:
            n = mesh.worker_core_from_logical_core(c)
            coords += [n.x, n.y]
        row = first_row + r
        for j, c in enumerate(group):
            rt[c] = addr + [row, j, lead.x, lead.y] + sizes + coords
    work = -(-pos_bytes // 32) * 32 + 2 * keys * 4 + seg_ints(topk) * 4
    bins = per_row * ((-(-2048 // per_row) + 3) // 4 * 4)  # see qsa_select.cpp
    comm = 3 * bins * 4 + 16 * per_row + 32 + 16 * per_row
    kernels = [kernel("qsa_select.cpp", where, ttnn.ReaderConfigDescriptor(), ct, rt)]
    cbs = [
        cb(0, 1, ttnn.uint32, where, page_size=work),
        cb(1, 1, ttnn.uint32, where, page_size=comm),
    ]
    if rt2:
        second = core_set(cores[: rows - first])
        kernels.append(
            kernel(
                "qsa_select.cpp",
                second,
                ttnn.WriterConfigDescriptor(),
                ct,
                rt2,
                defines=[("CB_BASE", "2")],
            )
        )
        cbs += [
            cb(2, 1, ttnn.uint32, second, page_size=work),
            cb(3, 1, ttnn.uint32, second, page_size=comm),
        ]
    program = ttnn.ProgramDescriptor(
        kernels=kernels,
        semaphores=[
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, where, 0)
            for i in (0, 1, 2)
        ],
        cbs=cbs,
    )
    return ttnn.generic_op([scores, pos, sel], program)


def gather_kv(
    cores: list[ttnn.CoreCoord],
    k_cache: ttnn.Tensor,
    v_cache: ttnn.Tensor,
    sel: ttnn.Tensor,
    table: ttnn.Tensor,
    pos: ttnn.Tensor,
    kc: ttnn.Tensor,
    vc: ttnn.Tensor,
    cpos: ttnn.Tensor,
    rows: int,
    topk: int = TOPK,
    chunk: int = 64,
):
    """The K and V of every row's selected groups and own group into the compact caches kc, vc
    [rows, 1, S, 256] (see qsa_gather.cpp), and their last positions into cpos (int32 [rows]).
    chunk: the keys per chunk of the SDPA that reads them."""
    assert k_cache.dtype == kc.dtype
    assert v_cache.dtype == vc.dtype
    pages = [TILE_BYTES[c.dtype] for c in (k_cache, v_cache)]
    page = max(pages)
    seg = seg_ints(topk)
    select_cores = sel.shape[-1] // seg
    per_row = len(cores) // rows
    assert per_row >= 1
    where = core_set(cores[: per_row * rows])
    s_tiles = kc.shape[2] // TILE
    table_bytes = table.shape[-1] * 4
    pos_bytes = pos.shape[-1] * 4
    io = [k_cache, v_cache, sel, table, pos, kc, vc, cpos]
    ct = [
        select_cores,
        seg,
        per_row,
        s_tiles,
        table_bytes,
        pos_bytes,
        rows,
        chunk // TILE,
    ]
    addr = [t.buffer_address() for t in io]
    rt = {
        cores[r * per_row + j]: addr + [r, j]
        for r in range(rows)
        for j in range(per_row)
    }

    head = (
        _align32(pos_bytes) + 32 * select_cores + 64 + _align32(table_bytes)
    )  # per cache
    size = (
        2 * head
        + 2 * 8 * page
        + 2 * 8 * 8 * 64
        + 32 * select_cores
        + _align32(pos_bytes)
    )
    # K on one data movement RISC, V on the other, each in the format of its cache
    configs = (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
    formats = [
        (pages[i], *FORMATS[c.dtype][:2]) for i, c in enumerate((k_cache, v_cache))
    ]
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "qsa_gather.cpp",
                where,
                config,
                [*formats[i], *ct, i, page, *accessor_args(*io)],
                rt,
            )
            for i, config in enumerate(configs)
        ],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, where, page_size=size)],
    )
    return ttnn.generic_op(io, program)


def score(
    cores: list[ttnn.CoreCoord],
    q: ttnn.Tensor,
    cache: ttnn.Tensor,
    hsum: ttnn.Tensor,
    table: ttnn.Tensor,
    pos: ttnn.Tensor,
    sums: ttnn.Tensor,
    lanes: int,
    rows_per_lane: int,
    blocks: int,
):
    """The decode scores of the indexer: for every row r of lane b and b's cache block i, row r's
    head-summed relu(q . key) of the block's groups into `sums` (`score_pages`). Only blocks with
    groups visible to the lane's rows are scored and written, from `pos` at run time. q: the queries
    [4 rows to a tile, 128] (rows 4 r + h); hsum: the head sums [32, q rows] (`head_sums`)."""

    qt = q.shape[-2] // TILE
    assert hsum.shape[-1] == q.shape[-2]
    assert q.shape[-1] == KEY_DIM
    where = core_set(cores)
    table_bytes, pos_bytes = table.shape[-1] * 4, pos.shape[-1] * 4

    bf16, f32 = ttnn.bfloat16, ttnn.float32
    kt = KEY_DIM // TILE
    cbs = [
        cb(0, qt * kt, bf16, where),
        cb(1, 2 * kt, cache.dtype, where),
        cb(2, qt, bf16, where),
        cb(3, 2, ttnn.uint32, where, 32),
        cb(4, 2 * qt, f32, where),
        cb(5, 2, f32, where),
        cb(
            6,
            1,
            ttnn.uint32,
            where,
            page_size=_align32(pos_bytes) + _align32(table_bytes),
        ),
        cb(7, 1, ttnn.uint32, where, page_size=_align32(pos_bytes)),
    ]
    n = len(cores)
    io_r = [q, cache, table, pos, hsum]
    reader_ct = [qt, lanes, rows_per_lane, table_bytes, pos_bytes, n]
    reader_ct.append(TILE_BYTES[cache.dtype])
    reader_ct += accessor_args(*io_r)
    writer_ct = [lanes, rows_per_lane, pos_bytes, n, blocks] + accessor_args(pos, sums)
    raddr = [t.buffer_address() for t in io_r]
    waddr = [t.buffer_address() for t in (pos, sums)]
    kernels = [
        kernel(
            "qsa_score_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_ct,
            {c: raddr + [j] for j, c in enumerate(cores)},
        ),
        kernel(
            "qsa_score_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            writer_ct,
            {c: waddr + [j] for j, c in enumerate(cores)},
        ),
        kernel(
            "qsa_score_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True),
            [qt, lanes],
            {c: [] for c in cores},
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([*io_r, sums], program)


def _norm_constants(eps: float, dim: int) -> list[int]:

    return [f32_bits(eps), f32_bits(1.0 / dim)]


def indexer_heads(
    place: Placement,
    x: ttnn.Tensor,
    col_base: int,
    gamma: ttnn.Tensor,
    rope: tuple[ttnn.Tensor, ttnn.Tensor],
    pos: ttnn.Tensor,
    rings: list[ttnn.Tensor],
    rows_per_lane: int,
    q: ttnn.Tensor,
    heads: int,
    eps: float,
):
    """From the `row_tiles` projection x of B rows, whose indexer columns start at column tile
    `col_base` (heads query heads, then the raw key, KEY_DIM each): the normalized, rotated query
    heads into rows 4 b + h of q [rows, KEY_DIM] (bf16 TILE), and the raw keys into the rings of
    their lanes (see the module docstring), `rows_per_lane` rows per lane. rope: the step's cos /
    sin rows [1, 1, 32, KEY_DIM]."""

    batch = tile_rows(x)
    cols = KEY_DIM // TILE
    cores = place.cores(2 * batch)
    where = core_set(cores)
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [cb(i, cols, bf16, where) for i in (0, 16, 3, 5, 6, 10)]
    cbs += [cb(7, 4, bf16, where), cb(8, cols, f32, where), cb(9, 1, f32, where)]
    cbs.append(cb(17, 1, ttnn.uint32, where, page_size=64 + 64 + pos.shape[-1] * 4))
    cos, sin = rope
    reader_ct = [0, 3, 5, 6, 7, cols, heads, col_base]
    reader_ct += accessor_args(x, gamma, cos, sin)
    pos_bytes = pos.shape[-1] * 4
    writer_ct = [16, cols, heads, pos_bytes] + accessor_args(q, pos, rings[0])
    compute_ct = [0, 16, 3, 5, 6, 7, 8, 9, cols, cols // 2]
    compute_ct += _norm_constants(eps, KEY_DIM) + [10]
    raddr = [t.buffer_address() for t in (x, gamma, cos, sin)]
    waddr = [t.buffer_address() for t in (q, pos)]
    reader_rt: dict[ttnn.CoreCoord, list[int]] = {}
    writer_rt: dict[ttnn.CoreCoord, list[int]] = {}
    compute_rt: dict[ttnn.CoreCoord, list[int]] = {}
    for i, core in enumerate(cores):
        user, t = i // 2, 2 * (i % 2)
        ring = rings[min(user // rows_per_lane, len(rings) - 1)]
        reader_rt[core] = raddr + [user, t, 1]
        writer_rt[core] = waddr + [ring.buffer_address(), user, t]
        compute_rt[core] = [t, 1]
    kernels = [
        kernel(
            "qsa_heads_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_ct,
            reader_rt,
            [("TILE_H", str(batch))],
        ),
        kernel(
            "qsa_heads_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            writer_ct,
            writer_rt,
        ),
        shared_kernel(
            "compute_qkv_heads_norm_rope.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
            compute_ct,
            compute_rt,
            [("RAW_V", "1")],
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([x, gamma, cos, sin, q, pos, *rings], program)


def indexer_compress(
    place: Placement,
    rows: int,
    gamma: ttnn.Tensor,
    rope: tuple[ttnn.Tensor, ttnn.Tensor],
    pos: ttnn.Tensor,
    table: ttnn.Tensor,
    cache: ttnn.Tensor,
    rings: list[ttnn.Tensor],
    rows_per_lane: int,
    eps: float,
    staging: ttnn.Tensor | None = None,
):
    """The key of the group that each of the `rows` rows completes (pos % 4 == 3) from the raw keys
    of its lane's ring, into the cache. rope: per row the cos / sin row of position pos - 3. A
    cache of a type other than BF16 takes the keys through `staging` [32, KEY_DIM] (bf16 TILE)
    and `pack_keys`."""

    cols = KEY_DIM // TILE
    cores = place.cores(rows)
    where = core_set(cores)
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    pos_bytes, table_bytes = pos.shape[-1] * 4, table.shape[-1] * 4
    # raw 0, avg 1, x 2, out 16, gamma 3, cos 5, sin 6, scaler 7, sq 8, inv 9, n 10
    cbs = [cb(i, cols, bf16, where) for i in (0, 2, 16, 3, 5, 6, 10)]
    cbs += [cb(1, 1, bf16, where), cb(7, 1, bf16, where)]
    cbs += [cb(8, cols, f32, where), cb(9, 1, f32, where)]
    stage = 64 + -(-pos_bytes // 32) * 32 + 2 * KEY_DIM * 2
    cbs += [cb(i, 1, ttnn.uint32, where, page_size=stage) for i in (17, 18)]
    cos, sin = rope
    io_r = [gamma, cos, sin, pos]
    reader_ct = [0, 1, 3, 5, 6, 7, cols, pos_bytes] + accessor_args(*io_r, rings[0])
    staged = cache.dtype != bf16
    out = staging if staged else cache
    assert out is not None
    writer_ct = [16, cols, pos_bytes, table_bytes, int(staged)]
    writer_ct += accessor_args(pos, table, out)
    compute_ct = [0, 1, 2, 16, 3, 5, 6, 7, 8, 9, 10, cols, cols // 2]
    compute_ct += _norm_constants(eps, KEY_DIM)
    raddr = [t.buffer_address() for t in io_r]
    waddr = [t.buffer_address() for t in (pos, table, out)]
    kernels = [
        kernel(
            "qsa_compress_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_ct,
            {
                c: raddr
                + [rings[min(u // rows_per_lane, len(rings) - 1)].buffer_address(), u]
                for u, c in enumerate(cores)
            },
        ),
        kernel(
            "qsa_compress_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            writer_ct,
            {c: waddr + [u] for u, c in enumerate(cores)},
        ),
        kernel(
            "qsa_compress_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
            compute_ct,
            {c: [] for c in cores},
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([*io_r, table, out, *rings], program)
    if staged:
        pack_keys(cores[0], out, pos, table, cache, rows)


def write_rows(
    mesh: ttnn.MeshDevice, src: ttnn.Tensor, rows: list[int], cache: ttnn.Tensor
):
    """Row i of src [N, KEY_DIM] (bf16 TILE) to row `rows[i]` of the indexer cache (`cache_row`) or of
    a ring (-1 skips it), on up to ROW_CORES cores (see qsa_rows.cpp)."""

    n = len(rows)
    assert src.shape[-2] >= n
    target = ttnn.from_torch(
        torch.tensor(rows, dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    cores = grid_cores(mesh)[:ROW_CORES]
    _pack_rows(cores, 0, src, target, n * 4, cache, cache, 32, n)
    target.deallocate(True)


def pack_keys(
    core: ttnn.CoreCoord,
    src: ttnn.Tensor,
    pos: ttnn.Tensor,
    table: ttnn.Tensor,
    cache: ttnn.Tensor,
    rows: int,
):
    """The decode keys of `indexer_compress(staged=...)`, row u of src [32, KEY_DIM], into the
    indexer cache: the key of the group that pos[u] completes, if any (see qsa_rows.cpp)."""
    pos_bytes, table_bytes = pos.shape[-1] * 4, table.shape[-1] * 4
    _pack_rows([core], 1, src, pos, pos_bytes, cache, table, table_bytes, rows)


def _pack_rows(
    cores: list[ttnn.CoreCoord],
    mode: int,
    src: ttnn.Tensor,
    map_: ttnn.Tensor,
    map_bytes: int,
    cache: ttnn.Tensor,
    table: ttnn.Tensor,
    table_bytes: int,
    n: int,
):

    assert src.shape[-1] == KEY_DIM
    assert cache.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
    page = TILE_BYTES[cache.dtype]
    where = core_set(cores)
    io = [src, map_, cache, table]
    ct = [mode, page, *FORMATS[cache.dtype], map_bytes, table_bytes]
    ct += accessor_args(*io)
    cols = KEY_DIM // TILE
    addr = [t.buffer_address() for t in io] + [n]
    if len(cores) == 1:
        rt = {cores[0]: addr + [0, cols, 0, 1]}
    else:  # core i: column i % cols of the tile rows i // cols modulo len(cores) // cols
        assert len(cores) % cols == 0
        parts = len(cores) // cols
        rt = {
            c: addr + [i % cols, i % cols + 1, i // cols, parts]
            for i, c in enumerate(cores)
        }
    stage = -(-map_bytes // 32) * 32 + 32 + cols * (TILE_BYTES[ttnn.bfloat16] + page)
    program = ttnn.ProgramDescriptor(
        kernels=[kernel("qsa_rows.cpp", where, ttnn.ReaderConfigDescriptor(), ct, rt)],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, where, page_size=stage)],
    )
    ttnn.generic_op(io if table is not cache else io[:3], program)


ROW_CORES = 32  # cores of `write_rows`
ATTEND_SK = 8  # key tiles per chunk of `attend`


def attend(
    cores: list[ttnn.CoreCoord],
    q: ttnn.Tensor,
    k_cache: ttnn.Tensor,
    v_cache: ttnn.Tensor,
    table: ttnn.Tensor,
    sel: ttnn.Tensor,
    out: ttnn.Tensor,
    first: int,
    count: int,
    scale: float,
):
    """The sparse attention of a prefill pass: each row of q [1, 8, T, 256] (bf16, row i at position
    first + i for i < count) attends to the tokens of its groups in `sel` (int32 [T, seg_ints], see
    `select`) and of its own, incomplete group, read from the paged caches through the lane's
    `table` (int32 [1, width]) -> out [1, 1, T, 8 * 256] bf16. A tile row of 32 rows is a unit: it
    reads only the key tiles that one of its rows attends to (see qsa_attend_plan.cpp): the loader
    the keys, the planner the values, each on its own NoC. With at most half as many units as
    cores, two cores take a unit, four heads each."""

    heads, dim = q.shape[1], q.shape[3]
    assert (heads, dim) == (8, 256)
    T = q.shape[2]
    units = T // TILE
    split = 2 if 2 * units <= len(cores) else 1
    hs = heads // split  # the heads of a core
    cores = cores[: min(len(cores), units)] if split == 1 else cores[: 2 * units]
    n = len(cores)
    # core i: units u, u + step, ... with heads h0 .. h0 + hs - 1
    first_unit = [i % units if split > 1 else i for i in range(n)]
    step = units if split > 1 else n
    h0 = [hs * (i // units) if split > 1 else 0 for i in range(n)]
    per = [1 if split > 1 else -(-(units - i) // n) for i in range(n)]
    where = core_set(cores)
    sk = ATTEND_SK
    dt = dim // TILE
    k_page, v_page = TILE_BYTES[k_cache.dtype], TILE_BYTES[v_cache.dtype]
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    seg = sel.shape[-1]
    table_bytes = table.shape[-1] * 4
    # the key tiles of a full table: the programs do not depend on the pass's context
    cap = -(-table.shape[-1] * 2 // 32) * 32

    plan_bytes = (
        32 * _align32(seg * 4)
        + cap // 8
        + _align32(2 * cap)
        + 32
        + _align32(table_bytes)
    )
    cbs = [
        cb(0, hs * dt, bf16, where),
        cb(1, 2 * sk * dt, k_cache.dtype, where),
        cb(2, 2 * sk * dt, v_cache.dtype, where),
        cb(3, 2 * hs * sk, bf16, where),
        cb(4, 1, bf16, where),
        cb(5, 1, bf16, where),
        cb(6, hs * sk, f32, where),
        cb(7, hs * dt, bf16, where),
        cb(8, hs * dt, bf16, where),
        cb(9, hs, f32, where),
        cb(10, hs, f32, where),
        cb(11, hs, f32, where),
        cb(12, hs, f32, where),
        cb(13, hs, bf16, where),
        cb(14, hs * dt, bf16, where),
        cb(15, 2, ttnn.int32, where, page_size=16),
        cb(16, 4, ttnn.uint32, where, page_size=32),
        cb(17, 1, ttnn.uint32, where, page_size=plan_bytes),
        cb(18, 1, ttnn.uint32, where, page_size=_align32(table_bytes)),
    ]
    scale_bits = f32_bits(scale)
    plan_ct = [sk, seg, cap, v_page, table_bytes] + accessor_args(sel, v_cache, table)
    load_ct = [sk, k_page, units, table_bytes]
    load_ct += accessor_args(q, k_cache, table, out)
    load_addr = [t.buffer_address() for t in (q, k_cache, table, out)]
    heads_define = [("ATTEND_HEADS", str(hs))]
    defines = [
        *heads_define,
        ("STATS_GRANULARITY", "4"),
        ("SUB_EXP_GRANULARITY", str(min(sk, 4))),
        ("DHT_GRANULARITY", "4"),
        ("REDUCE_GRANULARITY", "2"),
        ("EXP_APPROX_MODE", "0"),
        ("SDPA_EXACT_FP32_ROW_MAX", "1"),
    ]
    kernels = [
        kernel(
            "qsa_attend_plan.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            plan_ct,
            {
                c: [sel.buffer_address(), first, count, first_unit[i], step, per[i]]
                + [v_cache.buffer_address(), table.buffer_address()]
                for i, c in enumerate(cores)
            },
            heads_define,
        ),
        kernel(
            "qsa_attend_load.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            load_ct,
            {
                c: load_addr + [first_unit[i], step, per[i], h0[i]]
                for i, c in enumerate(cores)
            },
            heads_define,
        ),
        kernel(
            "qsa_attend_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True),
            [sk, scale_bits],
            {c: [per[i]] for i, c in enumerate(cores)},
            defines,
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([q, k_cache, v_cache, table, sel, out], program)


def prefill_scores(
    cores: list[ttnn.CoreCoord],
    iq: ttnn.Tensor,
    cache: ttnn.Tensor,
    table: ttnn.Tensor,
    sums: ttnn.Tensor,
    first_row: int,
    groups: int,
):
    """The head-summed relu(q . key) of the pass rows `first_row` .. + R of the indexer queries
    iq [1, 4, T, 128] and every group key up to `groups`, read through the lane's `table` from
    the paired indexer cache -> sums [R, G] fp32 in group order (`prefill_select`). A unit is
    a tile row of the rows and a range of key tiles of 32 groups; each core takes one."""

    R, G = sums.shape[-2], sums.shape[-1]
    assert R % TILE == 0
    assert G % TILE == 0
    rows, gt = R // TILE, -(-groups // TILE)
    slices = max(1, min(gt, len(cores) // rows))
    units = [
        (r, gt * s // slices, gt * (s + 1) // slices - gt * s // slices)
        for r in range(rows)
        for s in range(slices)
    ]
    cores = cores[: len(units)]
    assert len(cores) == len(units)
    where = core_set(cores)
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    table_bytes = table.shape[-1] * 4
    cbs = [
        cb(0, 16, bf16, where),
        cb(1, 8, cache.dtype, where),
        cb(2, 4, f32, where),
        cb(3, 1, ttnn.uint32, where, page_size=-(-table_bytes // 32) * 32),
    ]
    qt = iq.shape[2] // TILE
    raddr = [t.buffer_address() for t in (iq, cache, table)]
    tr0 = first_row // TILE
    kernels = [
        kernel(
            "qsa_pscore_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            [qt, table_bytes, TILE_BYTES[cache.dtype]]
            + accessor_args(iq, cache, table),
            {c: raddr + [tr0 + r, k0, kn] for c, (r, k0, kn) in zip(cores, units)},
        ),
        kernel(
            "qsa_pscore_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            accessor_args(sums),
            {
                c: [sums.buffer_address(), r, k0, kn, G // TILE]
                for c, (r, k0, kn) in zip(cores, units)
            },
        ),
        kernel(
            "qsa_pscore_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True),
            [],
            {c: [kn] for c, (r, k0, kn) in zip(cores, units)},
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([iq, cache, table, sums], program)


# the groups of a context that `prefill_select` programs differ by: 32K tokens
SELECT_GROUPS = 8192


def prefill_select(
    cores: list[ttnn.CoreCoord],
    scores: ttnn.Tensor,
    sel: ttnn.Tensor,
    first: int,
    count: int,
    sel_first: int,
    topk: int = TOPK,
):
    """The `topk` best visible groups of each row of scores [R, G] (`prefill_scores`, pass rows
    `sel_first` .. + R at positions first + row, padding past `count`) into the rows of sel
    (int32 [T, seg_ints]), as `select` picks them (see qsa_pselect.cpp). Each data-movement
    processor of the cores takes consecutive rows."""
    R, G = scores.shape[-2], scores.shape[-1]
    seg = sel.shape[-1]
    assert seg == seg_ints(topk)
    units = 2 * len(cores)
    spans = [(R * i // units, R * (i + 1) // units) for i in range(units)]
    # the buffers hold G rounded up to SELECT_GROUPS, so a longer context reuses the program
    cap = -(-G // SELECT_GROUPS) * SELECT_GROUPS
    work = (
        2 * cap * 4 + 256 * 4 + -(-cap // 8 // 32) * 32 + seg * 4
    )  # see qsa_pselect.cpp
    ct = [topk, seg] + accessor_args(scores, sel)
    addr = [scores.buffer_address(), sel.buffer_address()]

    def args(i: int):
        r0, r1 = spans[i]
        return addr + [G // TILE, first, count, sel_first, r0, r1 - r0, G]

    where = core_set(cores)
    n = len(cores)
    kernels = [
        kernel(
            "qsa_pselect.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            ct,
            {c: args(i) for i, c in enumerate(cores)},
        ),
        kernel(
            "qsa_pselect.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            ct,
            {c: args(n + i) for i, c in enumerate(cores)},
            defines=[("CB_BASE", "1")],
        ),
    ]
    cbs = [cb(i, 1, ttnn.uint32, where, page_size=work) for i in (0, 1)]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([scores, sel], program)
