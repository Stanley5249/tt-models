"""Vocabulary-parallel output projection shared by the target and the MTP layer."""

import torch
import ttnn

from tt_models.models.gemma4.ops.dram_linear import linear_blocks
from tt_models.models.gemma4.ops.lm_head import LmHead


class Head:
    def __init__(
        self, place, loader, weight: torch.Tensor, dtype=ttnn.bfloat8_b, name="lm_head"
    ):
        vocab, hidden = weight.shape
        assert vocab % (loader.tp * 32) == 0
        self.mesh = loader.mesh
        self.program = LmHead(place, hidden, vocab // loader.tp, dtype)
        self.weight = loader.put(
            name,
            lambda: linear_blocks(
                list(weight.T.chunk(loader.tp, dim=-1)), self.program.cols
            ),
            dtype,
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
        return self.winners(best, x.shape[2])

    def winners(self, best, rows):
        """Merge each chip's local argmax, breaking ties by vocabulary order."""
        pairs = ttnn.to_torch(
            best, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        )
        cells = pairs.reshape(self.mesh.get_num_devices(), -1, 2)[:, :rows]
        scores = cells[..., 0].contiguous().view(torch.float32)
        return cells[..., 1].long().gather(0, scores.argmax(0, keepdim=True))[0]
