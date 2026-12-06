"""Start of a decode step: token embeddings and the first layer's input norm as one program."""

import ttnn

from tt_models.models.gemma4.ops.exchange import (
    CB_TX,
    PACKET,
    SEM_GATHER,
    SEM_REMOTE,
    direct_gateway,
)
from tt_models.models.gemma4.ops.program import (
    accessor_args,
    cb,
    compute_config,
    core_set,
    kernel,
)
from tt_models.models.gemma4.ops.tail import CB_Z, START, Tail

COLS = 4


def start_step(place, tokens, embed_table, gamma, eps: float):
    """tokens uint32 [1, B], embed_table [1, 1, V, H / 2] row-major (already scaled), every chip's half of
    the columns, gamma [1, 1, 32, H].

    Returns `row_tiles` tensors: the embedding rows x, and norm(x) * gamma. The workers of a chip's half
    read the rows and send them to their counterparts on the other chip.
    """
    x = place.row_tiles(2 * embed_table.shape[-1] // 32, tokens.shape[-1])
    h = _norm_rows(place, embed_table, gamma, eps, tokens.shape[-1], tokens=tokens, x=x)
    return x, h


def norm_row(place, x, row: int, gamma, eps: float):
    """norm(x[row]) * gamma as a `row_tiles` tensor of one row, for x [1, 1, T, H] bf16 TILE."""
    return _norm_rows(place, x, gamma, eps, 1, row=row)


def _norm_rows(place, source, gamma, eps, rows, tokens=None, x=None, row=None):
    width = gamma.shape[-1]
    cols_t = width // 32
    tail = Tail(START, eps, [gamma])
    outs = tail.allocate(place, cols_t, rows)
    n = cols_t // COLS
    from_tiles = tokens is None
    ids, residual = (source, source) if from_tiles else (tokens, x)

    program_links = []

    def build(_, workers, hub_core):
        hub = place.noc(hub_core)
        cores = [c for _, _, c in workers[:n]]
        where = core_set(cores)
        cbs = tail.buffers(place, n, COLS, rows) + [
            cb(0, 1, ttnn.uint32, where, 128 + rows * COLS * 64),
            cb(16, 4 * COLS, ttnn.bfloat16, where, rows=rows),
        ]
        sems = tail.semaphores(place)
        defines = tail.defines() + [("TILE_H", str(rows))]
        kernels, extra = [], []
        if from_tiles:
            defines.append(("FROM_TILES", "1"))
            assert row is not None
            base = [row, source.buffer_address(), cols_t]
        else:
            assert x is not None
            base = [t.buffer_address() for t in (tokens, source, x)]
            # this chip's columns, its owners, and what each sends
            chip = place.chips.index((workers, hub_core))
            owners = cores[chip * n // 2 : (chip + 1) * n // 2]
            others = place.chips[1 - chip][0][chip * n // 2 : (chip + 1) * n // 2]
            size = COLS * 64 * rows  # bytes of a bf16 tile of `rows` rows, per column
            packets = -(-size // PACKET)
            gate = place.noc(place.gateways[chip])
            extra = [chip * n // 2, n // 2, packets, gate.x, gate.y]
            defines.append(("TAIL_ARGS", str(len(tail.writer_args(outs)))))
            sems += [
                ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, place.everywhere, 0)
                for i in (SEM_GATHER, SEM_REMOTE)
            ]
            cbs.append(cb(CB_TX, 1, ttnn.uint32, place.everywhere, 2 * PACKET))
            program_links.append((chip, owners, [c for _, _, c in others], size))
        ct = [COLS, source.buffer_page_size(), hub.x, hub.y]
        ct += accessor_args(ids, source, residual) + tail.accessors(outs[0])
        kernels += [
            kernel(
                "start_writer.cpp",
                where,
                ttnn.WriterConfigDescriptor(),
                ct,
                {
                    c: base + [q] + tail.writer_args(outs) + extra
                    for q, c in enumerate(cores)
                },
                defines,
            ),
            kernel(
                "start_compute.cpp",
                where,
                compute_config(ttnn.MathFidelity.HiFi3, fp32=True, full_sync=True),
                [COLS],
                None,
                defines,
            ),
            kernel(
                "start_hub.cpp",
                core_set([hub_core]),
                ttnn.WriterConfigDescriptor(),
                [n] + place.mcast_args(),
                None,
                defines,
            ),
            tail.hub_kernel(hub_core, n, width, rows),
        ]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        for chip, owners, others, size in program_links:
            link = ttnn.setup_fabric_connection(
                mesh_device=place.mesh,
                src_fabric_node_id=place.nodes[chip],
                dst_fabric_node_id=place.nodes[1 - chip],
                link_idx=0,
                program_descriptor=program,
                worker_core=place.gateways[chip],
            )
            program.kernels = list(program.kernels) + [
                direct_gateway(
                    place, link, chip, owners, others, size * len(owners), CB_Z, CB_Z
                )
            ]
        program_links.clear()
        return program

    io = [source, gamma] if from_tiles else [tokens, source, gamma, x]
    place.run(io + outs, build)
    return outs[0]
