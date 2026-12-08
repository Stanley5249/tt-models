"""Qwen4 Gated DeltaNet block in decode: input projection, GDN core, output projection.

Each chip owns half of the key and value heads. The input projection gives every chip the q, k, v,
z, a and b columns of its heads (the layout of `GatedDeltaNet`), and the output projection adds the
other chip's partial sum, so the block output is whole on both chips.
"""

import torch
import ttnn

from tt_models.models.gemma4.common import TILE, WeightLoader
from tt_models.models.gemma4.ops.dram_linear import DramLinear, linear_blocks
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.prefetch import Item, Prefetcher
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.ops.gdn import DIM, GatedDeltaNet, GdnCache

STEP_ROWS = (1, 2, 4, 8)  # step sizes with convolution weights on the device


def fetched(prefetcher: Prefetcher | None, item: Item | None) -> dict:
    """The arguments of a `DramLinear` call whose weights the running prefetcher streams, if any."""
    if prefetcher is None or item is None or prefetcher.active(item) is None:
        return {}
    return {"item": item, "prefetcher": prefetcher}


class LinearAttentionOps:
    """The programs of the block, shared by all GDN layers."""

    def __init__(self, place: Placement, cfg, dtype=ttnn.bfloat8_b):
        self.place = place
        self.gdn = GatedDeltaNet(
            place,
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.rms_norm_eps,
        )
        H = cfg.hidden_size
        tp = place.mesh.get_num_devices()
        # 193 tiles in blocks of 8, as many as dest holds; bank 0 streams a third block
        self.in_proj = DramLinear(place, H, self.gdn.proj_tiles * TILE, 8, dtype)
        value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        self.out_proj = DramLinear(place, value_dim // tp, H, 3, dtype, exchange=True)


class LinearAttention:
    def __init__(
        self,
        loader: WeightLoader,
        weights: Weights,
        layer: str,
        key: str,
        ops: LinearAttentionOps,
    ):
        self.ops = ops
        self.prefetcher: Prefetcher | None = None
        self.in_item = self.out_item = None
        gdn = ops.gdn
        p = layer + "linear_attn."
        chips = loader.tp

        def get(name):
            return weights.tensor(p + name)

        def in_proj():
            qkv, z = get("in_proj_qkv.weight"), get("in_proj_z.weight")
            a, b = get("in_proj_a.weight"), get("in_proj_b.weight")
            key_dim = gdn.kh * chips * DIM
            per_chip = []
            for c in range(chips):
                q = slice(c * gdn.kh * DIM, (c + 1) * gdn.kh * DIM)
                v = slice(c * gdn.hv * DIM, (c + 1) * gdn.hv * DIM)
                heads = slice(c * gdn.hv, (c + 1) * gdn.hv)
                ab = torch.zeros(TILE, qkv.shape[1], dtype=qkv.dtype)
                ab[: gdn.hv], ab[gdn.hv : 2 * gdn.hv] = a[heads], b[heads]
                rows = [
                    qkv[q],
                    qkv[key_dim:][q],
                    qkv[2 * key_dim :][v],
                    z[v],
                    ab,
                ]
                per_chip.append(torch.cat(rows).T.contiguous())
            return linear_blocks(per_chip, ops.in_proj.cols)

        def out_proj():
            w = get("out_proj.weight")  # [H, value_dim]
            step = w.shape[1] // chips
            per_chip = [
                w[:, c * step : (c + 1) * step].T.contiguous() for c in range(chips)
            ]
            return linear_blocks(per_chip, ops.out_proj.cols)

        def put(name, build, op):
            return loader.put(
                f"{key}.{name}",
                build,
                op.dtype,
                shard_dim=0,
                memory_config=op.memory_config(),
            )

        self.in_proj = put("gdn_in_proj", in_proj, ops.in_proj)
        self.out_proj = put("gdn_out_proj", out_proj, ops.out_proj)
        self.core = gdn.upload(
            get("conv1d.weight"),
            get("A_log"),
            get("dt_bias"),
            get("norm.weight"),
            rows=STEP_ROWS,
        )

    def plan(self, prefetcher: Prefetcher):
        """Add the prefetched weights to the plan, in the order of their use."""
        self.prefetcher = prefetcher
        self.in_item = self.ops.in_proj.prefetch(self.in_proj, prefetcher)
        self.out_item = self.ops.out_proj.prefetch(self.out_proj, prefetcher)

    def cache(self) -> GdnCache:
        return self.ops.gdn.cache()

    def decode(self, x: ttnn.Tensor, cache: GdnCache, meta: ttnn.Tensor) -> ttnn.Tensor:
        """x: the mixed block input as `row_tiles` -> the block output as `row_tiles`, on both chips."""
        ops = self.ops
        proj = ops.in_proj(x, self.in_proj, **fetched(self.prefetcher, self.in_item))
        heads = ops.gdn(proj, self.core, cache, meta)
        proj.deallocate(True)  # pyrefly: ignore [missing-attribute] - one tensor without a tail
        out = ops.out_proj(
            heads, self.out_proj, **fetched(self.prefetcher, self.out_item)
        )
        heads.deallocate(True)
        return out
