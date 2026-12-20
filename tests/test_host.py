"""Host-only checks of the pure helpers: KV groups, prefill padding, sampler words."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import ttnn

from tt_models.common.ops import placement
from tt_models.common.ops.exchange import Exchange
from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.sampling import (
    MAX_TOP_K,
    PARAMS,
    sample_host,
    sampling_params,
    uniform,
)
from tt_models.common.ops.start import start_step
from tt_models.models.gemma4.kv_cache import kv_groups
from tt_models.models.gemma4.model import PIECE_ROWS, TILE, padded_length


def test_single_chip_rejects_exchange(monkeypatch: pytest.MonkeyPatch):
    mesh = Mock()
    mesh.compute_with_storage_grid_size.return_value = ttnn.CoreCoord(8, 8)
    mesh.dram_grid_size.return_value = ttnn.CoreCoord(1, 1)
    mesh.get_num_devices.return_value = 1
    monkeypatch.setattr(placement, "physical_coords", Mock(return_value=[]))
    place = placement.Placement(mesh)
    with pytest.raises(ValueError, match="two chips"):
        Exchange(place, workers=1, cols=1, rows=1)
    with pytest.raises(ValueError, match="two chips"):
        pair_reduce(place, Mock())
    with pytest.raises(ValueError, match="two chips"):
        start_step(place, Mock(), Mock(), Mock(), 1e-6)


def test_kv_groups_gemma4():
    # 25 sliding and 5 global layers: 5 sliding groups of 5 and 1 global group, as vLLM
    # forms them.
    types = (["sliding_attention"] * 5 + ["full_attention"]) * 5
    groups = kv_groups(types)
    assert sorted(set(groups)) == list(range(6))
    assert all(groups[i] == 5 for i, t in enumerate(types) if t == "full_attention")
    assert all(groups.count(g) == 5 for g in range(6))


def test_padded_length():
    assert padded_length(1) == TILE
    assert padded_length(TILE + 1) == PIECE_ROWS
    assert padded_length(1, alone=False) == PIECE_ROWS
    assert padded_length(1000) == 1024


def test_sampling_params_words():
    words = sampling_params(
        4,
        [0.0, 0.5, 1.0, 1.0],
        [1, 64, 8, 2],
        [1.0, 0.9, 1.0, 1.0],
        [None, 3, 2**64 - 1, None],
    )
    assert words.shape == (4, PARAMS)
    assert torch.all(words[0] == 0)  # greedy rows carry no parameters
    assert words[1, 1] == 64
    assert words[1, 3] == 3
    assert words[1, 4] == 0
    assert words[2, 3] == -1
    assert words[2, 4] == -1
    with pytest.raises(ValueError, match="top_k"):
        sampling_params(1, [1.0], [MAX_TOP_K + 1], [1.0], [0])


def test_host_sampler_is_seeded_by_position():
    logits = torch.randn(1000)
    a = sample_host(logits, 1.0, 64, 0.95, 7, 100)
    assert a == sample_host(logits, 1.0, 64, 0.95, 7, 100)
    assert 0.0 <= uniform(7, 100) < 1.0
    assert uniform(7, 100) != uniform(7, 101)
    assert sample_host(logits, 0.0, 64, 0.95, 7, 100) == int(logits.argmax())


def _blocks(m: torch.Tensor) -> list[tuple[float, ...]]:
    """Sorted rows of 16 values that share a BFP exponent once tilized, all-zero ones left out."""
    rows = m.reshape(-1, 16)
    return sorted(tuple(r.tolist()) for r in rows[rows.any(-1)])


def test_weight_layouts_keep_bfp_blocks():
    # A checkpoint quantized for the [in, out] layout that the matmuls read, such as
    # Xylolabs' BFP4 GPTQ one, packs exactly only if each block of 16 output
    # channels of one input channel reaches the device as one tile-row block.
    from tt_models.common.ops.dram_linear import linear_blocks
    from tt_models.common.ops.feed_forward import down_blocks, gate_up_units

    E, H, inter, tp = 2, 256, 128, 2
    gate_up = torch.arange(E * 2 * inter * H, dtype=torch.float32).reshape(
        E, 2 * inter, H
    )
    down = torch.arange(E * H * inter, dtype=torch.float32).reshape(E, H, inter)
    for packed, source in (
        (gate_up_units(gate_up, tp), gate_up.transpose(1, 2)),
        (down_blocks(down, tp, stride=3), down.transpose(1, 2)),
        (linear_blocks(list(gate_up[0].T.chunk(tp, dim=-1)), cols=3), gate_up[0].T),
    ):
        assert _blocks(packed) == _blocks(source)
    assert _blocks(gate_up) != _blocks(gate_up.transpose(1, 2))  # orientation matters


def test_cache_names(tmp_path: Path):
    from tt_models.models.gemma4.checkpoint import (
        DEFAULT_MODEL,
        QAT_MODEL,
        QAT_REVISION,
        cache_name,
    )

    assert DEFAULT_MODEL == "google/gemma-4-26B-A4B-it"
    hub = tmp_path / ("models--" + QAT_MODEL.replace("/", "--")) / "snapshots"
    assert cache_name(hub / QAT_REVISION) == "gemma4-26b-qat"
    names = {
        cache_name(
            tmp_path / "models--google--gemma-4-26B-A4B-it" / "snapshots" / QAT_REVISION
        ),
        cache_name(hub / "other-revision"),
        cache_name(tmp_path / "a" / "bfp4-mlp"),
        cache_name(tmp_path / "b" / "bfp4-mlp"),
        cache_name(tmp_path / "gemma4-26b-qat"),
        cache_name(hub / QAT_REVISION / "bfp4-mlp"),
    }
    assert len(names) == 6
    assert "gemma4-26b-qat" not in names


def test_tool_parser_replaces_gemma4():
    from vllm.tool_parsers import ToolParserManager

    from tt_models.models.gemma4 import tool_parser

    parser = ToolParserManager.get_tool_parser("gemma4")
    assert parser is tool_parser.Gemma4ToolParser
    assert parser.structural_tag_model == tool_parser.TAG_MODEL


def test_gemma4_config_rejects_unknown_keys():
    from pydantic import ValidationError

    from tt_models.models.gemma4.tenstorrent import Gemma4Config

    assert Gemma4Config.model_validate({"kv_pool_gib": "0.2"}).kv_pool_gib == 0.2
    with pytest.raises(ValidationError):
        Gemma4Config.model_validate({"kv_pool": 1})


def test_stream_choice_is_stored_and_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tt_models.common.ops import routes

    monkeypatch.setattr(routes, "STEPS", 2000)
    banks = [(0, 0), (0, 11), (5, 0), (5, 11)]
    workers = [(x, y) for y in range(3) for x in range(4)]
    spare = [(4, y) for y in range(4)]
    coords = {c: (c[0] + 1, c[1] + 1) for c in workers + spare}
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    first = routes.choose_streams(banks, coords, workers, spare)
    again = routes.choose_streams(banks, dict(reversed(coords.items())), workers, spare)
    assert again == first
    assert len(list(tmp_path.rglob("routes/*"))) == 1
    annealer = routes._Annealer(banks, coords, workers, spare)
    annealer.run(steps=2000)
    n = len(banks)
    assert first.workers == [
        [annealer.state["worker", b, w] for w in range(2)] for b in range(n)
    ]
    assert first.prefetch == [annealer.state["prefetch", b, 0] for b in range(n)]
    assert first.prefetch_noc == [annealer.state["noc", b, 0] for b in range(n)]


def test_kernels_share_one_multicast():
    """A multicast that starts while another is moving can hang the NoC, see multicast.hpp."""
    source = Path(placement.__file__).parents[2]
    kernels = [*source.rglob("*.cpp"), *source.rglob("*.hpp")]
    users = {
        p.name
        for p in kernels
        if "_multicast(" in p.read_text().replace("get_noc_", "")
    }
    assert users == {"multicast.hpp"}
