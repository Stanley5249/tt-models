"""Wormhole decoder blocks with resident residuals and experts."""

import torch
import ttnn

from tt_models.models.gemma4.common import HIFI2, WeightLoader, all_reduce
from tt_models.models.gemma4.ops.router import route
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.device_gdn import DeviceGDN, GDNState
from tt_models.models.qwen4.residual import GatedResidual


class ResidentBlock:
    """Shared gated residual and MoE operations in tiled BF16 layout."""

    def __init__(
        self, loader: WeightLoader, weights: Weights, index: int, config, layer
    ):
        self.mesh = loader.mesh
        self.experts = layer.get_submodule("mlp.experts")
        self.op = self.experts.op
        prefix = f"model.language_model.layers.{index}"
        self.attn_mix = GatedResidual(
            self.mesh, layer.get_submodule("attn_hyper_connection")
        )
        self.moe_mix = GatedResidual(
            self.mesh, layer.get_submodule("mlp_hyper_connection")
        )
        if not config.norm_topk_prob:
            raise ValueError("resident MoE requires renormalized top-k routing")
        self.top_k = config.num_experts_per_tok

        def matrix(name, dtype=ttnn.bfloat8_b, pad=0):
            def build():
                w = weights.tensor(f"{prefix}.mlp.{name}.weight").T.contiguous()
                if pad:
                    w = torch.nn.functional.pad(w, (0, pad))
                return w[None, None]

            return loader.put(f"{prefix}.device_moe.{name}", build, dtype)

        self.router = matrix("gate", ttnn.bfloat16)
        self.scale = loader.put(
            "qwen4_router_scale",
            lambda: torch.ones(1, 1, 1, config.num_experts),
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self.gate = matrix("shared_expert.gate_proj")
        self.up = matrix("shared_expert.up_proj")
        self.down = matrix("shared_expert.down_proj")
        self.shared_gate = matrix("shared_expert_gate", ttnn.bfloat16, pad=31)

    def upload(self, hidden, *, on_device=True):
        """Replicate a batch-one host residual over the two chips."""
        return ttnn.from_torch(
            hidden.unsqueeze(0).contiguous(),
            device=self.mesh if on_device else None,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def download(self, hidden):
        """Return a host residual at the boundary of a resident run."""
        return ttnn.to_torch(
            hidden, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        )[0]

    def moe(self, hidden):
        """Run top-k routing, tensor-parallel routed experts and the shared expert."""

        def matmul(a, b, **kwargs):
            return ttnn.matmul(a, b, compute_kernel_config=HIFI2, **kwargs)

        routing = route(
            matmul(hidden, self.router, dtype=ttnn.float32), self.scale, self.top_k
        )
        partial = self.op(hidden, routing, self.experts.gate_up, self.experts.down)
        routed = all_reduce(self.op.place, partial)
        shared = matmul(
            ttnn.silu(matmul(hidden, self.gate)) * matmul(hidden, self.up), self.down
        )
        coefficient = ttnn.slice(
            matmul(hidden, self.shared_gate), [0, 0, 0, 0], [1, 1, hidden.shape[2], 1]
        )
        return routed + shared * ttnn.sigmoid(coefficient)

    def finish(self, attention, injection):
        """Inject the attention result and run the second half of the block."""
        residual = self.attn_mix.inject(attention, injection)
        mixed, injection = self.moe_mix.mix(residual)
        return self.moe_mix.inject(self.moe(mixed), injection)


class DeviceBlock(ResidentBlock):
    """Execute a complete GDN layer in tiled BF16 residual layout."""

    def __init__(self, loader, weights, index, config, layer):
        super().__init__(loader, weights, index, config, layer)
        prefix = f"model.language_model.layers.{index}.linear_attn"
        self.gdn = DeviceGDN(loader, weights, prefix, config, self.op.place)

    def attention(self, hidden, state: GDNState):
        """Return attention output, accepted-prefix state, and final state."""
        if hidden.shape[2] == 2:
            output, (accepted, complete) = self.gdn.verify(hidden, state)
            return output, accepted, complete
        output, complete = self.gdn(hidden, state)
        return output, None, complete

    def __call__(self, hidden, state: GDNState):
        mixed, injection = self.attn_mix.mix(hidden)
        attention, accepted, complete = self.attention(mixed, state)
        return self.finish(attention, injection), accepted, complete
