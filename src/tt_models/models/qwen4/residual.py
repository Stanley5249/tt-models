"""Device-resident Qwen4 gated residual mixing and block injection."""

import torch
import ttnn


class GatedResidual:
    """Replicated gated residual weights on a mesh.

    Inputs and outputs are replicated tiled BF16 tensors shaped [1, 1, T, H*C].
    ``mix`` returns [1, 1, T, H] and an opaque injection state; pass that state
    and the block output to ``inject``. The original input remains caller-owned.
    Weights are BFP8 except the small injection projection and norm weights,
    which use BF16. Construct once per checkpoint mixer and keep it resident.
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

        self.norm = [
            upload((1 + w.float()).bfloat16().reshape(1, 1, 1, -1), ttnn.bfloat16)
            for w in module.hc_norm.weight.detach().chunk(self.count)
        ]
        self.down = upload(
            module.input_mix_weight_down.weight.detach().T, ttnn.bfloat8_b
        )
        self.up = upload(module.input_mix_weight_up.weight.detach().T, ttnn.bfloat8_b)
        self.injection = None
        if module.block_inject_weight is not None:
            weight = module.block_inject_weight.weight.detach().T
            # Tiled matmul requires a full tile of output columns.
            weight = torch.nn.functional.pad(weight, (0, 32 - self.count))
            self.injection = upload(weight, ttnn.bfloat16)

    def _parts(self, x):
        shape = list(x.shape)
        return [
            ttnn.slice(
                x, [0, 0, 0, i * self.hidden], shape[:-1] + [(i + 1) * self.hidden]
            )
            for i in range(self.count)
        ]

    def mix(self, residual):
        """Return mixed block input and state needed for injection, or None."""
        parts = self._parts(residual)
        normed = [
            ttnn.rms_norm(part, weight=weight, epsilon=self.eps)
            for part, weight in zip(parts, self.norm, strict=True)
        ]
        combined = ttnn.concat(normed, dim=-1)
        low = ttnn.silu(ttnn.matmul(combined, self.down) * (1 / self.count))
        gates = self._parts(ttnn.sigmoid(ttnn.matmul(low, self.up)))
        mixed = normed[0] * gates[0]
        for part, gate in zip(normed[1:], gates[1:], strict=True):
            mixed = mixed + part * gate
        mixed = mixed * (1 / self.count)
        if self.injection is None:
            return mixed, None
        weights = (
            ttnn.sigmoid(ttnn.matmul(combined, self.injection) * (1 / self.count)) * 2
        )
        return mixed, (residual, weights)

    def inject(self, block_output, state):
        """Add the gated block output to each original residual stream."""
        residual, weights = state
        shape = list(weights.shape)
        parts = self._parts(residual)
        result = []
        for i, part in enumerate(parts):
            gate = ttnn.slice(weights, [0, 0, 0, i], shape[:-1] + [i + 1])
            result.append(part + block_output * gate)
        return ttnn.concat(result, dim=-1)
