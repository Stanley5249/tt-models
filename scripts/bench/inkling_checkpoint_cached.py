"""Compare a real Inkling block during prefill and cached decode."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING, override

import torch
import ttnn
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopShortConvolution,
    Inkling2LoopSlidingDecoderLayer,
    get_relative_distance,
)

from scripts.bench.inkling_checkpoint_layer import (
    EXPERTS,
    EXPERTS_HASH,
    TOKEN_ID,
    ReferenceExperts,
    SimExperts,
    Slices,
    load_fixture,
)
from tt_models.common.ops.placement import Placement
from tt_models.models.inkling2.attention import enable_attention
from tt_models.models.inkling2.cache import DecoderCache
from tt_models.models.inkling2.short_conv import ShortConvolution

if TYPE_CHECKING:
    from collections.abc import Iterator

STEPS = (("prefill", 2), ("decode 1", 1), ("decode 2", 1))
# Token 42 reaches these additional experts after the first position.
MORE_EXPERTS = (4, 7, 11, 31, 48, 55, 66, 81, 91, 122)
MORE_EXPERTS_HASH = "c159491fa9fcff745926012c0e22bfad34c76b0ef6b3449a59445576c975817f"
ALL_EXPERTS = EXPERTS + MORE_EXPERTS


class ObserveRoutes(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.routes: list[list[list[int]]] = []

    @override
    def forward(
        self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        self.routes.append(ids.tolist())
        return torch.zeros_like(x)


def steps(
    layer: Inkling2LoopSlidingDecoderLayer,
    x: torch.Tensor,
    cache: DynamicCache,
    mesh: ttnn.MeshDevice | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    for stage, count in STEPS:
        rows = x.expand(1, count, -1)
        positions = torch.arange(count)[None] + cache.get_seq_length()
        mask = create_sliding_window_causal_mask(
            config=layer.self_attn.config,
            inputs_embeds=rows,
            attention_mask=None,
            cache=cache,
            position_ids=positions,
        )
        yield (
            stage,
            layer(
                rows,
                rows.new_zeros(1, count, 0, rows.shape[-1]),
                relative_distance=get_relative_distance(rows, cache, True),
                attention_mask=mask,
                position_ids=positions,
                cache=cache,
                inkling_tt_mesh=mesh,
                inkling_tt_cache=cache if isinstance(cache, DecoderCache) else None,
            ),
        )
    if cache.get_seq_length() != 4:
        raise ValueError(f"Expected four cached tokens, got {cache.get_seq_length()}")


def enable_short_convolutions(
    layer: Inkling2LoopSlidingDecoderLayer, mesh: ttnn.MeshDevice
) -> None:
    for owner, name in (
        (layer, "post_attention_convolution"),
        (layer, "post_mlp_convolution"),
        (layer.self_attn.k_proj, "sconv"),
        (layer.self_attn.v_proj, "sconv"),
    ):
        source = getattr(owner, name)
        if not isinstance(source, Inkling2LoopShortConvolution):
            raise TypeError(f"Expected a static short convolution for {name}")
        owner.add_module(name, ShortConvolution(source, mesh))


@torch.inference_mode()
def run(slices: Slices, *, dtype: str) -> None:
    cfg, layer, x = load_fixture(slices)
    probe = ObserveRoutes()
    layer.mlp.add_module("experts", probe)
    list(steps(layer, x, DynamicCache(config=cfg)))
    selected = {expert for step in probe.routes for row in step for expert in row}
    if selected != set(ALL_EXPERTS):
        raise ValueError(f"Unexpected router selection: {sorted(selected)}")
    print(f"Four copies of token {TOKEN_ID}; selected {len(selected)} experts")
    weights = slices.experts((EXPERTS, EXPERTS_HASH), (MORE_EXPERTS, MORE_EXPERTS_HASH))
    ref = ReferenceExperts(weights, ALL_EXPERTS)
    layer.mlp.add_module("experts", ref)
    expected = dict(steps(layer, x, DynamicCache(config=cfg)))

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    cache = None
    try:
        place = Placement(mesh)
        cache = DecoderCache(cfg, place, 4)
        bridge = SimExperts(place, cfg, ref, getattr(ttnn, dtype))
        layer.mlp.add_module("experts", bridge)
        enable_attention(cfg)
        enable_short_convolutions(layer, mesh)

        failures = []
        for (stage, got), routes in zip(
            steps(layer, x, cache, mesh), probe.routes, strict=True
        ):
            if [sorted(row) for row in bridge.last_ids] != [
                sorted(row) for row in routes
            ]:
                raise ValueError(f"{stage}: TT and CPU selected different experts")
            want = expected[stage]
            error = ((got - want).norm(dim=-1) / want.norm(dim=-1)).max()
            print(
                f"{dtype} {stage}: max token relative L2 {error:.6f}, "
                f"max |Δhidden| {(got - want).abs().max():.6f}"
            )
            if not torch.isfinite(got).all() or error > 0.04:
                failures.append(stage)
        if failures:
            raise ValueError(f"4% block smoke limit exceeded: {', '.join(failures)}")
    finally:
        if cache is not None:
            cache.close()
        ttnn.close_mesh_device(mesh)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument(
        "--weight-dtype", choices=("bfloat4_b", "bfloat8_b"), default="bfloat8_b"
    )
    args = parser.parse_args()
    if not os.environ.get("TT_METAL_SIMULATOR"):
        parser.error("set TT_METAL_SIMULATOR to the single-chip Wormhole library")
    run(Slices(args.scratch), dtype=args.weight_dtype)


if __name__ == "__main__":
    main()
