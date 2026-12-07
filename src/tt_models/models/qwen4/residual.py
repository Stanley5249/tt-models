"""Device-resident Qwen4 gated residual mixing and block injection."""

import torch
import ttnn

from tt_models.models.gemma4.common import HIFI3
from tt_models.models.qwen4.tile_columns import inject_streams, stream_mix


class GatedResidual:
    """Replicated gated residual weights on a mesh.

    Inputs and outputs are replicated tiled BF16 tensors shaped [1, 1, T, H*C].
    ``mix`` returns [1, 1, T, H] and an opaque injection state; pass that state
    and the block output to ``inject``. The original input remains caller-owned.
    Projections use BFP8 and the norm weights use FP32. Construct once per checkpoint mixer and keep it resident.
    """

    def __init__(self, mesh, module, *, eps: float = 1e-6):
        self.count = int(module.hc_count)
        self.hidden = int(module.hidden_size)
        self.eps = eps
        self.mesh = mesh

        def upload(x, dtype):
            return ttnn.from_torch(
                x.contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        self.norm = upload(
            (1 + module.hc_norm.weight.detach().float())
            .bfloat16()
            .reshape(1, 1, 1, -1),
            ttnn.bfloat16,
        )
        down = module.input_mix_weight_down.weight.detach().T
        self.rank = down.shape[-1]
        self.has_injection = module.block_inject_weight is not None
        if self.has_injection:
            weight = module.block_inject_weight.weight.detach().T
            injection = torch.nn.functional.pad(weight, (0, 32 - self.count))
            down = torch.cat((down, injection), dim=-1)
        self.down = upload(down / self.count, ttnn.bfloat8_b)
        self.up = upload(module.input_mix_weight_up.weight.detach().T, ttnn.bfloat8_b)

    def mix(self, residual):
        """Return mixed block input and state needed for injection, or None."""
        rows = residual.shape[-2]
        streams = ttnn.reshape(residual, (1, 1, rows * self.count, self.hidden))
        normed = ttnn.rms_norm(ttnn.typecast(streams, ttnn.float32), epsilon=self.eps)
        combined = ttnn.typecast(
            ttnn.reshape(normed, residual.shape) * self.norm, ttnn.bfloat16
        )
        projected = ttnn.matmul(combined, self.down, compute_kernel_config=HIFI3)
        low = (
            ttnn.slice(projected, [0, 0, 0, 0], [1, 1, rows, self.rank])
            if self.has_injection
            else projected
        )
        low = ttnn.silu(low)
        gates = ttnn.sigmoid(ttnn.matmul(low, self.up, compute_kernel_config=HIFI3))
        mixed = stream_mix(combined, gates, self.count)
        if not self.has_injection:
            return mixed, None
        return mixed, (residual, projected)

    def inject(self, block_output, state):
        """Add the gated block output to each original residual stream."""
        residual, projected = state
        if self.rank % 32 == 0 and self.count <= 16:
            return inject_streams(residual, block_output, projected, self.rank)
        rows = block_output.shape[-2]
        weights = ttnn.slice(
            projected, [0, 0, 0, self.rank], [1, 1, rows, self.rank + self.count]
        )
        weights = ttnn.sigmoid(weights) * 2
        gate = ttnn.reshape(weights, (1, rows, self.count, 1))
        block = ttnn.reshape(block_output, (1, rows, 1, self.hidden))
        return residual + ttnn.reshape(block * gate, residual.shape)
