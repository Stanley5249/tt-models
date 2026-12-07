"""Single-token tensor-parallel Qwen4 Gated DeltaNet attention."""

from dataclasses import dataclass

import torch
import ttnn

from tt_models.models.gemma4.common import HIFI2, WeightLoader, all_reduce
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.gdn import gdn_step


@dataclass(frozen=True)
class GDNState:
    """Per-sequence convolution history and recurrent state, both on device.

    The history is oldest first and holds the pre-convolution Q, K and V
    projections. A step returns a new state, leaving its input usable for rollback.
    """

    history: tuple[tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor], ...]
    recurrent: ttnn.Tensor


class DeviceGDN:
    """Resident TP2 weights and a functional single-token attention step."""

    def __init__(
        self, loader: WeightLoader, weights: Weights, prefix: str, config, place
    ):
        if loader.tp != 2:
            raise ValueError("DeviceGDN requires a two-device mesh")
        self.loader = loader
        self.mesh = loader.mesh
        self.place = place
        self.k_heads = config.linear_num_key_heads
        self.v_heads = config.linear_num_value_heads
        self.k_dim = config.linear_key_head_dim
        self.v_dim = config.linear_value_head_dim
        self.kernel = config.linear_conv_kernel_dim
        self.eps = config.rms_norm_eps
        if self.k_heads % 2 or self.v_heads % 2 or self.v_heads % self.k_heads:
            raise ValueError("GDN heads must be evenly shardable and grouped")
        if config.hidden_act != "silu" or (
            config.output_gate_type or config.hidden_act
        ) not in ("silu", "sigmoid"):
            raise ValueError("DeviceGDN supports SiLU convolution and output gates")
        self.output_gate = (
            ttnn.sigmoid if config.output_gate_type == "sigmoid" else ttnn.silu
        )
        sizes = (
            self.k_heads * self.k_dim,
            self.k_heads * self.k_dim,
            self.v_heads * self.v_dim,
        )

        def put(name, build, dtype=ttnn.bfloat16, shard_dim=None):
            return loader.put(prefix + ".device_gdn." + name, build, dtype, shard_dim)

        def projection(name, tensor):
            return put(
                name, lambda: tensor().T.contiguous()[None, None], ttnn.bfloat8_b, 3
            )

        self.qkv = tuple(
            projection(
                name,
                lambda i=i: weights.tensor(prefix + ".in_proj_qkv.weight").split(
                    sizes, dim=0
                )[i],
            )
            for i, name in enumerate(("q", "k", "v"))
        )
        self.z = projection("z", lambda: weights.tensor(prefix + ".in_proj_z.weight"))
        self.a = projection("a", lambda: weights.tensor(prefix + ".in_proj_a.weight"))
        self.b = projection("b", lambda: weights.tensor(prefix + ".in_proj_b.weight"))
        self.out = put(
            "out",
            lambda: weights.tensor(prefix + ".out_proj.weight").T.contiguous()[
                None, None
            ],
            ttnn.bfloat8_b,
            2,
        )
        self.conv = tuple(
            tuple(
                put(
                    f"conv_{part}_{tap}",
                    lambda part=part, tap=tap: (
                        weights.tensor(prefix + ".conv1d.weight")
                        .split(sizes, dim=0)[part][:, 0, tap]
                        .reshape(1, 1, 1, -1)
                    ),
                    shard_dim=3,
                )
                for tap in range(self.kernel)
            )
            for part in range(3)
        )
        self.dt = put(
            "dt",
            lambda: weights.tensor(prefix + ".dt_bias").reshape(1, 1, 1, -1),
            ttnn.float32,
            3,
        )
        self.decay = put(
            "decay",
            lambda: (
                weights.tensor(prefix + ".A_log").float().exp().reshape(1, 1, 1, -1)
            ),
            ttnn.float32,
            3,
        )
        self.norm = put(
            "norm", lambda: weights.tensor(prefix + ".norm.weight").reshape(1, 1, 1, -1)
        )

    def initial_state(self):
        """Allocate a fresh state for one independent sequence."""

        def upload(x, dim):
            return ttnn.from_torch(
                x,
                device=self.mesh,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=dim),
            )

        widths = (
            self.k_heads * self.k_dim,
            self.k_heads * self.k_dim,
            self.v_heads * self.v_dim,
        )
        history = tuple(
            tuple(
                upload(torch.zeros(1, 1, 1, width, dtype=torch.bfloat16), 3)
                for width in widths
            )
            for _ in range(self.kernel - 1)
        )
        recurrent = upload(torch.zeros(1, self.v_heads, self.k_dim, self.v_dim), 1)
        return GDNState(history, recurrent)

    def __call__(self, hidden, state: GDNState):
        """Consume replicated [1, 1, 1, hidden] and return replicated output and state."""
        if tuple(hidden.shape)[:3] != (1, 1, 1):
            raise ValueError("DeviceGDN accepts one token for one sequence")

        def project(w):
            return ttnn.matmul(hidden, w, compute_kernel_config=HIFI2)

        current = tuple(project(w) for w in self.qkv)
        window = (*state.history, current)
        convolved = []
        for part in range(3):
            terms = [
                window[tap][part] * self.conv[part][tap] for tap in range(self.kernel)
            ]
            total = terms[0]
            for term in terms[1:]:
                total = total + term
            convolved.append(ttnn.silu(total))
        q, k, v = (
            ttnn.transpose(ttnn.reshape(x, (1, 1, heads // 2, dim)), 1, 2)
            for x, heads, dim in zip(
                convolved,
                (self.k_heads, self.k_heads, self.v_heads),
                (self.k_dim, self.k_dim, self.v_dim),
                strict=True,
            )
        )
        beta = ttnn.sigmoid(project(self.b))
        a = ttnn.typecast(project(self.a), ttnn.float32) + self.dt
        g = ttnn.neg(self.decay * ttnn.softplus(a))
        beta = ttnn.reshape(beta, (1, self.v_heads // 2, 1, 1))
        g = ttnn.reshape(g, (1, self.v_heads // 2, 1, 1))
        core, recurrent = gdn_step(q, k, v, g, beta, state.recurrent)
        z = ttnn.transpose(
            ttnn.reshape(project(self.z), (1, 1, self.v_heads // 2, self.v_dim)), 1, 2
        )
        core32 = ttnn.typecast(core, ttnn.float32)
        variance = ttnn.mean(ttnn.square(core32), dim=-1, keepdim=True)
        normalized = ttnn.typecast(core32 * ttnn.rsqrt(variance + self.eps), core.dtype)
        gated = normalized * self.norm * self.output_gate(z)
        flat = ttnn.reshape(
            ttnn.transpose(gated, 1, 2), (1, 1, 1, self.v_heads * self.v_dim // 2)
        )
        partial = ttnn.matmul(flat, self.out, compute_kernel_config=HIFI2)
        return all_reduce(self.place, partial), GDNState(window[1:], recurrent)
