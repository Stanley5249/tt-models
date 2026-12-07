"""Vocabulary-parallel output projection shared by the target and the MTP layer."""

import torch
import ttnn

from tt_models.models.gemma4.ops.dram_linear import linear_blocks
from tt_models.models.gemma4.ops.lm_head import LmHead


class Head:
    def __init__(self, place, loader, weight: torch.Tensor):
        vocab, hidden = weight.shape
        self.mesh = loader.mesh
        self.program = LmHead(place, hidden, vocab // loader.tp, ttnn.bfloat8_b)
        self.weight = loader.put(
            "lm_head",
            lambda: linear_blocks(
                list(weight.T.chunk(loader.tp, dim=-1)), self.program.cols
            ),
            ttnn.bfloat8_b,
            shard_dim=0,
            memory_config=self.program.memory_config(),
        )

    def _upload(self, hidden: torch.Tensor):
        rows = hidden.reshape(-1, hidden.shape[-1])
        return ttnn.from_torch(
            rows[None, None],
            device=self.mesh,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def logits(self, hidden: torch.Tensor):
        x = self._upload(hidden)
        out = self.program.allocate_logits(x.shape[2])
        self.program(x, self.weight, out)
        return ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1)
        )[0, 0]

    def greedy(self, hidden: torch.Tensor):
        x = self._upload(hidden)
        best = self.program(x, self.weight)
        pairs = ttnn.to_torch(
            best, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        )
        cells = pairs.reshape(2, -1, 2)[:, : x.shape[2]]
        winners = cells[..., 1].long()
        scores = cells[..., 0].contiguous().view(torch.float32)
        return torch.where(scores[0] >= scores[1], winners[0], winners[1])
