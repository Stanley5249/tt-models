"""Decode attention head reshaping: QKV projection row -> normalized, rotated heads, and back.

The kernels come from the Gemma 4 demo of tt-metal (Apache-2.0, see their headers).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ttnn

from tt_models.common.ops.norm import f32_bits
from tt_models.common.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
    tile_rows,
)

if TYPE_CHECKING:
    from tt_models.common.ops.placement import Placement


TILE = 32


def heads_memory_config(
    place: Placement, batch: int, head_dim: int, first: int = 0, rows: int = 1
):
    """L1 height-sharded, one user per core: the layout of the decode SDPA and cache update ops.
    rows: tile rows per user, for the cache update of several rows of a user."""
    start = ttnn.CoreCoord(first % place.grid.x, first // place.grid.x)
    grid = ttnn.num_cores_to_corerangeset_in_subcoregrids(
        start, batch, place.everywhere, True
    )
    return ttnn.create_sharded_memory_config(
        shape=(rows * TILE, head_dim),
        core_grid=grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def qkv_heads(
    place: Placement,
    x: ttnn.Tensor,
    hq: int,
    hkv: int,
    dim: int,
    gq: ttnn.Tensor,
    gk: ttnn.Tensor,
    rope: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor],
    eps: float,
    raw_v: bool = False,
    user_rows: int = 1,
):
    """x: `row_tiles` tensor of B rows and (hq + 2 hkv) * dim columns in L1 -> q [1, B, hq, dim],
    k and v [1, B, hkv, dim]. With `user_rows` R > 1, k and v are [1, B / R, R * 32, dim] instead:
    the R tile rows of each user of R consecutive rows on one core, as `paged_fused_update_cache`
    with `rows_per_user` wants them.

    q and k are RMS-normalized with gammas `gq` / `gk` ([1, 1, 1, dim]) and rotated; v is only
    normalized, or with `raw_v` left as it is. rope: (cos table, sin table, ids): row-major
    [1, 1, positions, dim] tables and the uint32 [1, B] table row of every user.
    """
    cos, sin, rope_ids = rope
    device = x.device()
    batch = tile_rows(x)
    cols = dim // TILE
    # k and v of a user lie on different cores, as the fused cache update wants, if there are enough
    R = user_rows
    users = batch // R
    apart = 2 * users <= place.grid.x * place.grid.y
    memory = [heads_memory_config(place, batch, dim)] + [
        heads_memory_config(place, users, dim, n, R) for n in (0, users * apart)
    ]
    shapes = [[1, batch, hq, dim]] + [
        [1, users, R * TILE, dim] if R > 1 else [1, batch, hkv, dim]
    ] * 2
    outs = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape(shapes[t]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory[t]
        )
        for t in range(3)
    ]
    per_core = 1 if 3 * batch <= place.grid.x * place.grid.y else 3
    cores = place.cores(3 * batch if per_core == 1 else batch)
    where = core_set(cores)
    homes = [place.noc(c) for c in place.cores(batch + users * apart)]
    shard = cols * 2048  # bytes of a tile row of a user's shard
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [cb(i, cols, bf16, where) for i in (0, 16, 3, 5, 6, 10)]
    cbs += [
        cb(7, 4, bf16, where),
        cb(8, cols, f32, where),
        cb(9, 1, f32, where),
    ]
    reader_ct = [0, 3, 5, 6, 7, cols, hq, hkv, 4 * batch]
    reader_ct += accessor_args(x, gq, gk, cos, sin, rope_ids)
    compute_ct = [0, 16, 3, 5, 6, 7, 8, 9, cols, cols // 2]
    compute_ct += [f32_bits(eps), f32_bits(1.0 / dim), 10]
    addr = [t.buffer_address() for t in (x, gq, gk, cos, sin, rope_ids)]
    out_addr = [t.buffer_address() for t in outs]
    reader_rt: dict[ttnn.CoreCoord, list[int]] = {}
    writer_rt: dict[ttnn.CoreCoord, list[int]] = {}
    compute_rt: dict[ttnn.CoreCoord, list[int]] = {}
    for i, core in enumerate(cores):
        user, t0 = (i // 3, i % 3) if per_core == 1 else (i, 0)
        reader_rt[core] = addr + [user, t0, per_core]
        writer_rt[core] = [t0, per_core]
        for t, address in enumerate(out_addr):
            if t == 0:
                home = homes[user]
            else:  # k and v: tile row user % R of user // R
                home = homes[user // R + users * (t == 2 and apart)]
                address += user % R * shard
            writer_rt[core] += [home.x, home.y, address]
        compute_rt[core] = [t0, per_core]
    kernels = [
        kernel(
            "reader_qkv_heads_norm_rope.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            reader_ct,
            reader_rt,
            [("TILE_H", str(batch))],
        ),
        kernel(
            "writer_qkv_heads_norm_rope.cpp",
            where,
            ttnn.WriterConfigDescriptor(),
            [16, cols],
            writer_rt,
        ),
        kernel(
            "compute_qkv_heads_norm_rope.cpp",
            where,
            compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
            compute_ct,
            compute_rt,
            [("RAW_V", "1")] if raw_v else [],
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([x, gq, gk, cos, sin, rope_ids] + outs, program)
    return outs


def concat_heads(
    place: Placement,
    x: ttnn.Tensor,
    heads: int,
    rows: int,
    gate: ttnn.Tensor | None = None,
    gate_first: int = 0,
):
    """x [1, B, heads (padded to 32), dim] bf16 TILE interleaved -> `row_tiles` tensor of `rows`
    rows (the first B of them live) and heads * dim columns."""
    batch, dim = x.shape[1], x.shape[3]
    cols = dim // TILE
    out = place.row_tiles(heads * cols, rows)
    n_grid = place.grid.x * place.grid.y
    # a unit is one column tile of the head dim and a group of heads
    group = next(h for h in range(1, heads + 1) if cols * -(-heads // h) <= n_grid)
    groups = -(-heads // group)
    # The group size makes each unit fit on a separate core.
    cores = place.cores(cols * groups)
    where = core_set(cores)
    inputs = [x, out] if gate is None else [x, out, gate]
    ct = [batch, heads, cols, group, groups] + accessor_args(*inputs)
    extra = [] if gate is None else [gate.buffer_address()]
    rt = {
        core: [x.buffer_address(), out.buffer_address(), i, *extra]
        for i, core in enumerate(cores)
    }
    fmt = ttnn.bfloat16
    cbs = [cb(3, batch, fmt, where), cb(0, group, fmt, where, rows=rows)]
    defines = [("TILE_H", str(rows))]
    kernels = []
    if gate is not None:
        defines.append(("GATE_FIRST", str(gate_first)))
        cbs.extend(cb(i, group, fmt, where, rows=rows) for i in (1, 2))
        counts = {
            c: [min(group, heads - i % groups * group)] for i, c in enumerate(cores)
        }
        compute = compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True)
        kernels.append(
            kernel("concat_heads_gate.cpp", where, compute, [], counts, defines)
        )
    kernels.append(
        kernel(
            "concat_heads_decode.cpp",
            where,
            ttnn.ReaderConfigDescriptor(),
            ct,
            rt,
            defines,
        )
    )
    ttnn.generic_op(
        inputs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    )
    return out
