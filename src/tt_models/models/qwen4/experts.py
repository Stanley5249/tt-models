"""Tensor-parallel SwiGLU experts using the N300 weight-streaming program."""

import torch
import ttnn

from tt_models.models.gemma4.common import WeightLoader
from tt_models.models.gemma4.ops.feed_forward import (
    FeedForwardOp,
    down_blocks,
    gate_up_units,
)
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.gemma4.ops.routed_experts import routed_experts
from tt_models.models.qwen4.checkpoint import Weights


class DeviceExperts(torch.nn.Module):
    """Keep all expert weights resident, reading only the experts routed for each block."""

    def __init__(
        self, op: FeedForwardOp, loader: WeightLoader, weights: Weights, prefix: str
    ):
        super().__init__()
        self.op = op
        self.mesh = loader.mesh
        self.gate_up = loader.put(
            prefix + ".gate_up",
            lambda: gate_up_units(weights.tensor(prefix + ".gate_up_proj"), loader.tp),
            op.dtype,
            shard_dim=0,
            memory_config=op.place.shard_memory_config(op.gu_tiles),
        )
        self.down = loader.put(
            prefix + ".down_compact",
            lambda: down_blocks(
                weights.tensor(prefix + ".down_proj"), loader.tp, op.down_stride
            ),
            op.dtype,
            shard_dim=0,
            memory_config=op.place.shard_memory_config(op.d_tiles),
        )

    @staticmethod
    def program(mesh, config):
        return FeedForwardOp(
            Placement(mesh),
            config.hidden_size,
            config.moe_intermediate_size // mesh.get_num_devices(),
            config.num_experts,
            ttnn.bfloat4_b,
            ttnn.MathFidelity.HiFi2,
            silu=True,
            compact_down=True,
        )

    def forward(
        self, hidden: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor
    ):
        full = len(hidden) // 32 * 32
        if len(hidden) > 8 and len(hidden) % 32:
            chunks = [full] if full else []
            tail = len(hidden) - full
            chunks.extend(min(8, tail - i) for i in range(0, tail, 8))
            return torch.cat(
                [
                    self.forward(x, i, w)
                    for x, i, w in zip(
                        hidden.split(chunks),
                        indices.split(chunks),
                        weights.split(chunks),
                        strict=True,
                    )
                ]
            )
        mapper = ttnn.ReplicateTensorToMesh(self.mesh)

        def upload(x, layout):
            return ttnn.from_torch(
                x[None, None],
                dtype=ttnn.bfloat16,
                device=self.mesh,
                layout=layout,
                mesh_mapper=mapper,
            )

        if len(hidden) >= 32 and len(hidden) % 32 == 0:
            x = upload(hidden, ttnn.TILE_LAYOUT)
            ids, order = indices.sort(dim=-1)
            # Compact pages contain sorted uint16 expert IDs followed by their BF16 weights.
            packed = torch.cat(
                [ids.to(torch.int16), weights.gather(1, order).view(torch.int16)],
                dim=-1,
            )
            selected = upload(
                packed.view(torch.bfloat16).reshape(len(hidden) // 32, -1),
                ttnn.ROW_MAJOR_LAYOUT,
            )
            partials = routed_experts(
                self.op, x, selected, 0, self.gate_up, self.down, indices.shape[1]
            )
        else:
            rows, width = hidden.shape
            height = 1 << (rows - 1).bit_length()
            routes = hidden.new_zeros((height, self.op.experts))
            routes[:rows].scatter_(1, indices, weights)
            padded = torch.nn.functional.pad(hidden, (0, 0, 0, height - rows))
            # The decode program uses two 16-column faces per short tile.
            packed = padded.reshape(height, width // 32, 2, 16).permute(1, 2, 0, 3)
            x = upload(packed.reshape(width // 32, height * 32), ttnn.ROW_MAJOR_LAYOUT)
            selected = upload(routes, ttnn.ROW_MAJOR_LAYOUT)
            partials = self.op(x, selected, self.gate_up, self.down)
            chips = ttnn.to_torch(
                partials, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
            )
            summed = chips.sum(dim=0).reshape(width // 32, 2, height, 16)
            return summed.permute(2, 0, 1, 3).reshape(height, width)[:rows]
        chips = ttnn.to_torch(
            partials, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        )
        return chips.sum(dim=0)[0]
