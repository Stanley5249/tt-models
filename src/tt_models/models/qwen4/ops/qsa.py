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

from pathlib import Path

import ttnn

from tt_models.models.gemma4.ops.program import (
    TILE_BYTES,
    accessor_args,
    cb,
    core_set,
    kernel,
    source,
)

KERNELS = Path(__file__).with_name("kernels")
TILE = 32
GROUP = 4  # tokens per indexer key
TOPK = 512  # groups a query attends to
SLOTS = 16  # groups per cache block of 64 positions
KEY_DIM = 128


def _kernel(name: str, *args, **kwargs):
    return kernel(source(KERNELS, name), *args, **kwargs)


def cache_blocks(blocks: int) -> int:
    """The tile rows of an indexer cache of `blocks` blocks."""
    return -(-blocks // 2)


def cache_row(block: int, group: int) -> int:
    """The cache row of a block's group (`write_rows`)."""
    return (block // 2) * TILE + (block % 2) * SLOTS + group


def seg_ints(topk: int = TOPK) -> int:
    """Ints per core segment of a `select` row: its count, then its group ids, to 32 bytes."""
    return -(-(topk + 1) // 8) * 8


def gather_pages(
    cores,
    src: ttnn.Tensor,
    table: ttnn.Tensor,
    pos: ttnn.Tensor,
    out: ttnn.Tensor,
    tiles_per_block: int,
    lanes: int,
    rows_per_lane: int,
    blocks: int,
    block: int = 64,
    zero_rest: bool = False,
    half: bool = False,
):
    """Copy the blocks of every lane's table (row `lane * rows_per_lane` of `table`) up to the lane's
    last position in `pos` (int32 [rows]) from the paged `src` into `out`: lane b's block i to tiles
    (b * blocks + i) * tiles_per_block on. The cores split each lane's blocks. With `zero_rest`,
    the lane's later blocks up to `blocks` are zeros. With `half`, src is an indexer cache, whose
    blocks take half a tile row each: they go to the upper half of their output tiles."""
    page = TILE_BYTES[src.dtype]
    per_lane = max(1, len(cores) // lanes)
    split = -(-blocks // per_lane)
    where = core_set(cores[: per_lane * lanes])
    table_bytes = table.shape[-1] * 4
    pos_bytes = pos.shape[-1] * 4
    ct = [tiles_per_block, page, rows_per_lane, block, int(zero_rest), int(half)]
    ct += accessor_args(src, table, pos, out)
    addr = [t.buffer_address() for t in (src, table, pos, out)]
    rt = {}
    for b in range(lanes):
        for k in range(per_lane):
            rt[cores[b * per_lane + k]] = (
                addr
                + [b, k * split, split]
                + [
                    table_bytes,
                    pos_bytes,
                    blocks,
                ]
            )
    stage = 2 * 32 + -(-table_bytes // 32) * 32 + -(-pos_bytes // 32) * 32 + 8 * page
    program = ttnn.ProgramDescriptor(
        kernels=[
            _kernel("qsa_pages.cpp", where, ttnn.ReaderConfigDescriptor(), ct, rt)
        ],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, where, page_size=stage)],
    )
    return ttnn.generic_op([src, table, pos, out], program)


def select(
    mesh,
    cores,
    scores: ttnn.Tensor,
    pos: ttnn.Tensor,
    sel: ttnn.Tensor,
    rows: int,
    rows_per_lane: int,
    blocks: int,
    topk: int = TOPK,
    first_row: int = 0,
):
    """Per row r of `first_row` .. + `rows` of `scores` (see qsa_select.cpp), the `topk` best visible
    groups into row r of `sel` (int32 [rows, C * seg_ints]), from the scores of the lane of r
    (`r // rows_per_lane`), whose blocks are tile columns `lane * blocks` on. Every row gets
    C = len(cores) // rows cores; with more rows than cores, up to twice as many, each core runs
    two rows, one on each data-movement processor."""
    per_row = max(1, len(cores) // rows)
    assert rows <= 2 * len(cores)
    assert sel.shape[-1] == per_row * seg_ints(topk)
    s_cols = scores.shape[-1] // TILE
    keys = -(-blocks // per_row) * SLOTS
    pos_bytes = pos.shape[-1] * 4
    first = min(rows, len(cores))  # rows on the first processor
    where = core_set(cores[: per_row * first])
    ct = [topk, per_row, seg_ints(topk), SLOTS] + accessor_args(scores, pos, sel)
    sizes = [s_cols, blocks, pos_bytes, keys]
    addr = [t.buffer_address() for t in (scores, pos, sel)]
    rt, rt2 = {}, {}
    for r in range(rows):
        if r >= first:  # a second row of a core, which has no other cores
            n = mesh.worker_core_from_logical_core(cores[r - first])
            row = first_row + r
            rt2[cores[r - first]] = (
                addr + [row, row // rows_per_lane, 0, n.x, n.y] + sizes + [n.x, n.y]
            )
            continue
        group = cores[r * per_row : (r + 1) * per_row]
        lead = mesh.worker_core_from_logical_core(group[0])
        coords = []
        for c in group:
            n = mesh.worker_core_from_logical_core(c)
            coords += [n.x, n.y]
        row = first_row + r
        for j, c in enumerate(group):
            rt[c] = (
                addr + [row, row // rows_per_lane, j, lead.x, lead.y] + sizes + coords
            )
    work = -(-pos_bytes // 32) * 32 + 64 * 64 + 2 * keys * 4 + seg_ints(topk) * 4
    bins = per_row * ((-(-256 // per_row) + 3) // 4 * 4)  # see qsa_select.cpp
    comm = 3 * bins * 4 + 16 * per_row + 32 + 16 * per_row
    kernels = [_kernel("qsa_select.cpp", where, ttnn.ReaderConfigDescriptor(), ct, rt)]
    cbs = [
        cb(0, 1, ttnn.uint32, where, page_size=work),
        cb(1, 1, ttnn.uint32, where, page_size=comm),
    ]
    if rt2:
        second = core_set(cores[: rows - first])
        kernels.append(
            _kernel(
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


MASK_TILES = 128  # key tiles of a `mask` item: 256 KB of L1


def mask(
    cores, sel: ttnn.Tensor, pos: ttnn.Tensor, out: ttnn.Tensor, first_row: int = 0
):
    """The additive mask of R query rows over the keys of a pass, into rows `first_row` .. + R of
    out [1, 1, *, W * 32] bf16: 0 at the tokens of each row's groups in `sel` (int32
    [R, C * seg_ints], see `select`) and of its own incomplete group up to its position in `pos`
    (int32 [R]), -inf elsewhere. Items of up to MASK_TILES tiles of a tile row go to the cores in
    turn."""
    rows, width = pos.shape[-1], out.shape[-1] // TILE
    assert rows % TILE == 0
    assert first_row % TILE == 0
    assert first_row + rows <= out.shape[-2]
    segments = -(-width // MASK_TILES)
    split = -(-width // segments)
    items = [
        (tr, c0, min(split, width - c0))
        for tr in range(rows // TILE)
        for c0 in range(0, width, split)
    ]
    used = cores[: min(len(cores), len(items))]
    ints = sel.shape[-1]
    pos_bytes = pos.shape[-1] * 4
    # a cached program keeps its runtime arg count, so the count is a compile arg (unread)
    most = -(-len(items) // len(used))
    ct = [ints // seg_ints(), seg_ints()] + accessor_args(sel, pos, out) + [most]
    addr = [t.buffer_address() for t in (sel, pos, out)]
    rt = {}
    for i, c in enumerate(used):
        mine = items[i :: len(used)]
        args = [v for item in mine for v in item]
        rt[c] = (
            addr
            + [width, pos_bytes, len(mine), first_row // TILE]
            + args
            + [0] * (3 * most - len(args))
        )
    up = lambda b: -(-b // 32) * 32  # noqa: E731
    stage = up(pos_bytes) + TILE * up(ints * 4) + split * 2048
    program = ttnn.ProgramDescriptor(
        kernels=[
            _kernel(
                "qsa_mask.cpp", core_set(used), ttnn.ReaderConfigDescriptor(), ct, rt
            )
        ],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, core_set(used), page_size=stage)],
    )
    return ttnn.generic_op([sel, pos, out], program)


FACE_ROWS = {ttnn.bfloat16: (32, 0), ttnn.bfloat8_b: (16, 64), ttnn.bfloat4_b: (8, 64)}


def gather_kv(
    cores,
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
    assert k_cache.dtype == v_cache.dtype == kc.dtype == vc.dtype
    page = TILE_BYTES[k_cache.dtype]
    row, exp = FACE_ROWS[k_cache.dtype]
    seg = seg_ints(topk)
    select_cores = sel.shape[-1] // seg
    per_row = len(cores) // rows
    assert per_row >= 1
    where = core_set(cores[: per_row * rows])
    s_tiles = kc.shape[2] // TILE
    table_bytes = table.shape[-1] * 4
    pos_bytes = pos.shape[-1] * 4
    io = [k_cache, v_cache, sel, table, pos, kc, vc, cpos]
    ct = [page, row, exp, select_cores, seg, per_row, s_tiles, table_bytes, pos_bytes]
    ct += [rows, chunk // TILE]
    addr = [t.buffer_address() for t in io]
    rt = {
        cores[r * per_row + j]: addr + [r, j]
        for r in range(rows)
        for j in range(per_row)
    }

    def up(x):
        return -(-x // 32) * 32

    head = up(pos_bytes) + 32 * select_cores + 64 + up(table_bytes)  # per cache
    size = 2 * head + 2 * 8 * page + 2 * 8 * 8 * 64 + 32 * select_cores + up(pos_bytes)
    # K on one data movement RISC, V on the other
    configs = (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
    program = ttnn.ProgramDescriptor(
        kernels=[
            _kernel("qsa_gather.cpp", where, config, ct + [i] + accessor_args(*io), rt)
            for i, config in enumerate(configs)
        ],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, where, page_size=size)],
    )
    return ttnn.generic_op(io, program)


def score(
    cores,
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
    """The decode scores of the indexer: for every row r and lane b's cache block i, row r's
    head-summed relu(q . key) of the block's keys into tile column b * blocks + i of
    sums [32, lanes * blocks * 32] fp32 (see qsa_select.cpp). Only blocks with groups visible to
    the lane's rows are scored and written, from `pos` at run time. q: the queries
    [4 rows to a tile, 128] (rows 4 r + h); hsum: the head sums [32, q rows] (`head_sums`)."""
    from tt_models.models.gemma4.ops.program import compute_config

    qt = q.shape[-2] // TILE
    assert hsum.shape[-1] == q.shape[-2]
    assert q.shape[-1] == KEY_DIM
    where = core_set(cores)
    table_bytes, pos_bytes = table.shape[-1] * 4, pos.shape[-1] * 4
    up = lambda b: -(-b // 32) * 32  # noqa: E731
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    kt = KEY_DIM // TILE
    cbs = [
        cb(0, qt * kt, bf16, where),
        cb(1, 2 * kt, bf16, where),
        cb(2, qt, bf16, where),
        cb(3, 2, ttnn.uint32, where, 32),
        cb(4, 2 * qt, f32, where),
        cb(5, 2, f32, where),
        cb(6, 1, ttnn.uint32, where, page_size=up(pos_bytes) + up(table_bytes)),
        cb(7, 1, ttnn.uint32, where, page_size=up(pos_bytes)),
    ]
    n = len(cores)
    io_r = [q, cache, table, pos, hsum]
    reader_ct = [qt, lanes, rows_per_lane, table_bytes, pos_bytes, n]
    reader_ct += accessor_args(*io_r)
    writer_ct = [lanes, rows_per_lane, pos_bytes, n, blocks] + accessor_args(pos, sums)
    raddr = [t.buffer_address() for t in io_r]
    waddr = [t.buffer_address() for t in (pos, sums)]
    kernels = [
        _kernel(
            "qsa_score_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_ct,
            {c: raddr + [j] for j, c in enumerate(cores)},
        ),
        _kernel(
            "qsa_score_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            writer_ct,
            {c: waddr + [j] for j, c in enumerate(cores)},
        ),
        _kernel(
            "qsa_score_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True),
            [qt, lanes],
            {c: [] for c in cores},
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([*io_r, sums], program)


GEMMA_KERNELS = KERNELS.parents[2] / "gemma4" / "ops" / "kernels"


def _norm_constants(eps: float, dim: int) -> list[int]:
    from tt_models.models.gemma4.ops.norm import f32_bits

    return [f32_bits(eps), f32_bits(1.0 / dim)]


def indexer_heads(
    place,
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
    from tt_models.models.gemma4.ops.program import compute_config, tile_rows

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
    reader_rt, writer_rt, compute_rt = {}, {}, {}
    for i, core in enumerate(cores):
        user, t = i // 2, 2 * (i % 2)
        ring = rings[min(user // rows_per_lane, len(rings) - 1)]
        reader_rt[core] = raddr + [user, t, 1]
        writer_rt[core] = waddr + [ring.buffer_address(), user, t]
        compute_rt[core] = [t, 1]
    kernels = [
        _kernel(
            "qsa_heads_reader.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_ct,
            reader_rt,
            [("TILE_H", str(batch))],
        ),
        _kernel(
            "qsa_heads_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            writer_ct,
            writer_rt,
        ),
        kernel(
            source(GEMMA_KERNELS, "compute_qkv_heads_norm_rope.cpp"),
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
    place,
    rows: int,
    gamma: ttnn.Tensor,
    rope: tuple[ttnn.Tensor, ttnn.Tensor],
    pos: ttnn.Tensor,
    table: ttnn.Tensor,
    cache: ttnn.Tensor,
    rings: list[ttnn.Tensor],
    rows_per_lane: int,
    eps: float,
):
    """The key of the group that each of the `rows` rows completes (pos % 4 == 3) from the raw keys
    of its lane's ring, into the cache. rope: per row the cos / sin row of position pos - 3."""
    from tt_models.models.gemma4.ops.program import compute_config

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
    writer_ct = [16, cols, pos_bytes, table_bytes] + accessor_args(pos, table, cache)
    compute_ct = [0, 1, 2, 16, 3, 5, 6, 7, 8, 9, 10, cols, cols // 2]
    compute_ct += _norm_constants(eps, KEY_DIM)
    raddr = [t.buffer_address() for t in io_r]
    waddr = [t.buffer_address() for t in (pos, table, cache)]
    kernels = [
        _kernel(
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
        _kernel(
            "qsa_compress_writer.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            writer_ct,
            {c: waddr + [u] for u, c in enumerate(cores)},
        ),
        _kernel(
            "qsa_compress_compute.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
            compute_ct,
            {c: [] for c in cores},
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([*io_r, table, cache, *rings], program)


def write_rows(mesh, src: ttnn.Tensor, rows: list[int], cache: ttnn.Tensor):
    """Row i of src [N, KEY_DIM] (bf16 TILE) to row `rows[i]` of the indexer cache (`cache_row`) or of
    a ring (-1 skips it), on one core (see qsa_rows.cpp)."""
    import torch

    n = len(rows)
    assert src.shape[-2] >= n
    assert src.shape[-1] == KEY_DIM
    target = ttnn.from_torch(
        torch.tensor(rows, dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    map_bytes = n * 4
    where = core_set([ttnn.CoreCoord(0, 0)])
    io = [src, target, cache]
    ct = accessor_args(*io)
    rt = {ttnn.CoreCoord(0, 0): [t.buffer_address() for t in io] + [n]}
    stage = -(-map_bytes // 32) * 32 + KEY_DIM // TILE * TILE_BYTES[ttnn.bfloat16]
    program = ttnn.ProgramDescriptor(
        kernels=[_kernel("qsa_rows.cpp", where, ttnn.ReaderConfigDescriptor(), ct, rt)],
        semaphores=[],
        cbs=[cb(0, 1, ttnn.uint32, where, page_size=stage)],
    )
    ttnn.generic_op(io, program)
    target.deallocate(True)
