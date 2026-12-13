"""Device checks with random weights (2 layers, real shapes): run with `pytest -m
device`.

Each check compares two device paths that must agree, so the thresholds are
tight: decode against a fresh prefill of the same positions, chunked and
prefix-hit prefill against one full prefill, and the greedy step against the
argmax of the full logits, ties included.
"""

from pathlib import Path
from typing import override

import pytest
import torch
import ttnn
from fake_checkpoint import FakeCheckpoint

from tt_models.common.mesh import open_n300
from tt_models.common.ops.lm_head import finish_step
from tt_models.models.gemma4.model import GREEDY, LOGITS, SAMPLE, Gemma4TT

pytestmark = pytest.mark.device

CACHE = Path(__file__).resolve().parents[1] / "cache"
PCC = 0.9995
TYPES = ["sliding_attention", "full_attention"]


def pcc(a: torch.Tensor, b: torch.Tensor):
    return torch.corrcoef(torch.stack([a.float().flatten(), b.float().flatten()]))[
        0, 1
    ].item()


def assert_close(got: torch.Tensor, ref: torch.Tensor, what: str):
    assert pcc(got, ref) > PCC, f"{what}: pcc {pcc(got, ref):.5f}"
    assert got.argmax() == ref.argmax(), f"{what}: argmax differs"


# one mesh per test: a model keeps its traces and KV until the mesh closes
@pytest.fixture
def mesh():
    with open_n300(trace_region_size=50_000_000) as m:
        yield m


def model(
    mesh: ttnn.MeshDevice,
    max_batch: int,
    ckpt: FakeCheckpoint | None = None,
    cache: str = "fake",
) -> Gemma4TT:
    return Gemma4TT(
        mesh,
        ckpt or FakeCheckpoint(TYPES),
        cache_root=CACHE / cache,
        max_batch=max_batch,
        num_layers=2,
    )


class TiedHead(FakeCheckpoint):
    """Embedding blocks copied over others, so their logits tie for every input.

    BFP8 shares an exponent among 16 neighbouring vocabulary columns, so only
    whole aligned blocks of columns give bit-equal weights.
    """

    BLOCK = 32

    def __init__(self):
        super().__init__(TYPES)
        half = self.config.vocab_size // 2
        # source block: the blocks that get its values
        self.copies = {
            0: (1024, half + 64),
            half: (half + 128,),
            half + 288: (half + 32,),
        }

    @override
    def get(self, name: str) -> torch.Tensor:
        w = super().get(name)
        if name == "embed_tokens.weight":
            w = w.clone()
            for src, dsts in self.copies.items():
                for dst in dsts:
                    w[dst : dst + self.BLOCK] = w[src : src + self.BLOCK]
        return w


def test_greedy_head_ties(mesh: ttnn.MeshDevice):
    """Equal logits within a chip and across the chips go to the lowest token id."""
    ckpt = TiedHead()
    m = model(mesh, 4, ckpt, cache="fake-ties")
    half = m.vocab // 2
    emb = ckpt.get("embed_tokens.weight")
    # e_5 ties with copies on both chips, e_{half+10} with a higher one on chip 1,
    # e_{half+300} with a lower one on chip 1, and zeros tie the whole vocabulary
    x = torch.stack([emb[5], emb[half + 10], emb[half + 300], torch.zeros_like(emb[0])])
    want = [5, half + 10, half + 44, 0]
    dev = ttnn.from_torch(
        x.to(torch.bfloat16)[None, None],
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    rm, rep = ttnn.ROW_MAJOR_LAYOUT, ttnn.ReplicateTensorToMesh(mesh)

    def state(t: torch.Tensor, dtype: ttnn.DataType) -> ttnn.Tensor:
        return ttnn.from_torch(t, dtype=dtype, layout=rm, device=mesh, mesh_mapper=rep)

    m.place.split_grid(True)
    buffer = m.logits_buffer(4)
    for logits in (None, buffer):
        best = m.lm_head(dev, m.lm_head_stream, logits)
        gathered = ttnn.all_gather(
            best,
            dim=2,
            cluster_axis=1,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            subdevice_id=ttnn.SubDeviceId(0),
        )
        tokens = state(torch.zeros(1, 4, dtype=torch.int32), ttnn.uint32)
        positions = state(torch.zeros(4, dtype=torch.int32), ttnn.int32)
        rope = state(torch.zeros(1, 4, dtype=torch.int32), ttnn.uint32)
        finish_step(gathered, tokens, positions, rope)
        got = ttnn.to_torch(ttnn.get_device_tensors(tokens)[0]).reshape(-1).tolist()
        assert got == want, f"logits={logits is not None}: {got}"
    host = m.host_logits(buffer.cpu())
    assert host.argmax(-1).tolist() == want


@pytest.mark.parametrize(
    ("prompt_len", "batch"), [(64, 1), (64, 4), (64, 16), (1100, 1)]
)
def test_decode_matches_prefill(mesh: ttnn.MeshDevice, prompt_len: int, batch: int):
    """decode(L) must match prefill(L + 1); 1100 tokens runs past the sliding window."""
    torch.manual_seed(0)
    steps = 2
    lens = [prompt_len + 37 * i for i in range(batch)]  # different lengths per user
    seqs = [torch.randint(10, 20000, (n + steps,)) for n in lens]
    m = model(mesh, batch)
    tables = m.allocate_kv_cache(batch, max(lens) + steps)
    m.prefill_many([(seqs[b][: lens[b]], 0, tables[:, b]) for b in range(batch)])
    decoded = []
    for i in range(steps):
        toks = torch.stack([seqs[b][lens[b] + i] for b in range(batch)])
        decoded.append(m.decode(toks, torch.tensor([n + i for n in lens]), tables))
    for b in range(batch):
        for i in range(steps):
            assert_close(
                decoded[i][b],
                m.prefill(seqs[b][: lens[b] + i + 1], 0, tables[:, b]),
                f"user {b} step {i}",
            )


def scheduled(m: Gemma4TT, table: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """table [groups, width] as vLLM sends it for computing [start, end)."""
    cache = m.require_kv()
    t = table.clone()
    for g, block in enumerate(cache.block_sizes):
        t[g, -(-end // block) :] = 0  # not allocated yet
        if cache.sliding[g]:
            # freed: wholly outside the window
            t[g, : max(start - m.window + 1, 0) // block] = 0
    return t


def test_chunked_prefill_and_prefix_hit(mesh: ttnn.MeshDevice):
    """Chunks and a prefix-cache hit give the same bits as one prefill, with page
    tables shaped as vLLM sends them."""
    torch.manual_seed(0)
    L, P = 2900, 1536
    seq = torch.randint(10, 20000, (L + 1,))
    other = torch.cat([seq[:P], torch.randint(10, 20000, (L - P,))])
    m = model(mesh, 1)
    tables = m.allocate_kv_cache(4, L + 1)
    cache = m.require_kv()
    ref = m.prefill(seq[:L], 0, tables[:, 0])
    ref_next = m.prefill(seq[: L + 1], 0, tables[:, 0])

    t = tables[:, 1]
    for a, b in ((0, 1024), (1024, 2048)):
        m.prefill(seq[:b], a, scheduled(m, t, a, b))
    chunked = m.prefill(seq[:L], 2048, scheduled(m, t, 2048, L))
    assert torch.equal(chunked, ref), "chunked prefill"
    step = m.decode(
        seq[L : L + 1], torch.tensor([L]), scheduled(m, t, L, L + 1)[:, None]
    )[0]
    assert_close(step, ref_next, "decode after chunked prefill")

    # Row 3 reads row 2's blocks below P, as a prefix-cache hit would. (A
    # standalone table reuses sliding blocks past 2112 positions, so the prefix
    # comes from a row that holds only P positions.)
    m.prefill(seq[:P], 0, tables[:, 2])
    t = tables[:, 3].clone()
    for g, block in enumerate(cache.block_sizes):
        t[g, : P // block] = tables[g, 2, : P // block]
    hit = m.prefill(other[:L], P, scheduled(m, t, P, L))
    assert torch.equal(hit, m.prefill(other[:L], 0, tables[:, 1])), "prefix hit"
    # The hit left row 2's blocks alone.
    assert_close(
        m.decode(seq[P : P + 1], torch.tensor([P]), tables[:, 2:3])[0],
        m.prefill(seq[: P + 1], 0, tables[:, 1]),
        "row 2 after the hit",
    )
    # Padding rows go to the null block 0, which no table maps a live position to.
    for kv in cache.layers:
        for c in (kv.k, kv.v):
            assert torch.isfinite(ttnn.to_torch(ttnn.get_device_tensors(c)[0])[0]).all()
    with pytest.raises(ValueError, match=r"must start on the .* block grid"):
        m.prefill(seq[:L], 1088, tables[:, 0])  # off the block grid


def test_prefill_many_matches_prefill(mesh: ttnn.MeshDevice):
    """Several requests in one pass, one a continuation and one longer than a pass,
    give each request's bits as its own prefill does."""
    torch.manual_seed(0)
    lens = [70, 144, 33, 300, 1500]
    seqs = [torch.randint(10, 20000, (n + 1,)) for n in lens]
    m = model(mesh, 8)
    tables = m.allocate_kv_cache(8, max(lens) + 1)
    grid = m.require_kv().grid
    m.prefill(seqs[3][:grid], 0, tables[:, 3])  # request 3 continues from `grid`
    starts = [0, 0, 0, grid, 0]
    got = m.prefill_many(
        [(seqs[i][: lens[i]], starts[i], tables[:, i]) for i in range(5)]
    )
    steps = m.decode(
        torch.stack([s[n] for s, n in zip(seqs, lens)]),
        torch.tensor(lens),
        tables[:, :5],
    )
    for i in range(5):
        ref = m.prefill(seqs[i][: lens[i]], 0, tables[:, i])
        assert torch.equal(got[i], ref), f"request {i}"
        ref_next = m.prefill(seqs[i][: lens[i] + 1], 0, tables[:, i])
        assert_close(steps[i], ref_next, f"decode after batched prefill, request {i}")


def test_inactive_rows_leave_live_kv_alone(mesh: ttnn.MeshDevice):
    """Padding rows (position -1) point at user 0's blocks, where an unskipped write
    would land."""
    torch.manual_seed(0)
    n = 40
    seq = torch.randint(10, 20000, (n + 3,))
    m = model(mesh, 2)
    tables = m.allocate_kv_cache(2, n + 3)
    m.prefill(seq[:n], 0, tables[:, 0])
    padded = tables.clone()
    padded[:, 1] = tables[:, 0]
    for i in range(3):
        got = m.decode(
            torch.stack([seq[n + i], seq[0]]), torch.tensor([n + i, -1]), padded
        )[0]
    assert_close(
        got, m.prefill(seq[: n + 3], 0, tables[:, 0]), "user 0 after padded steps"
    )


@pytest.mark.parametrize("batch", [4, 16])
def test_traced_steps_and_row_isolation(mesh: ttnn.MeshDevice, batch: int):
    """Traced LOGITS, GREEDY and SAMPLE steps agree with eager ones, and row 0's
    results do not depend on what the other rows hold."""
    torch.manual_seed(0)
    m = model(mesh, batch)
    tables = m.allocate_kv_cache(2 * batch, 200)
    seqs = torch.randint(10, 20000, (2 * batch, 130))
    # row 0 the same in both batches, the other rows different
    seqs[batch] = seqs[0]
    m.prefill_many([(seqs[r, :128], 0, tables[:, r]) for r in range(2 * batch)])
    decoder = m.decoder(batch)

    def run(rows: list[int], kind: str):
        decoder.load(seqs[rows, 128], torch.full((batch,), 128), tables[:, rows])
        if kind == SAMPLE:
            decoder.load_sampling(
                [1.0] * batch, [64] * batch, [0.95] * batch, [7] * batch
            )
        decoder.step(kind)
        logits = decoder.read_logits()[0] if kind == LOGITS else None
        return decoder.read_tokens()[:batch], logits

    first, second = list(range(batch)), list(range(batch, 2 * batch))
    eager = {k: run(first, k) for k in (LOGITS, GREEDY, SAMPLE)}
    decoder.capture()
    for k in (LOGITS, GREEDY, SAMPLE):
        tokens, logits = run(first, k)
        assert torch.equal(tokens, eager[k][0]), k
        if logits is not None:
            want = eager[k][1]
            assert want is not None
            assert torch.equal(logits, want), "traced logits"
        other, other_logits = run(second, k)
        assert other[0] == tokens[0], f"{k}: row 0 depends on the other rows"
        if logits is not None:
            assert other_logits is not None
            assert torch.equal(other_logits, logits), "row 0 logits"
    full = eager[LOGITS][1]
    assert full is not None
    assert eager[GREEDY][0][0] == full.argmax()
