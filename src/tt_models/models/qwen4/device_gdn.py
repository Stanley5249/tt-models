"""Tensor-parallel Qwen4 Gated DeltaNet attention for decode and verification."""

from dataclasses import dataclass

import torch
import ttnn

from tt_models.models.gemma4.common import HIFI2, HIFI3, WeightLoader, all_reduce
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.gdn import recurrent_step
from tt_models.models.qwen4.tile_columns import convolve


@dataclass(frozen=True)
class GDNState:
    """Per-sequence convolution history and recurrent state, both on device.

    The history is oldest first and holds the pre-convolution Q, K and V
    projections. A step returns a new state, leaving its input usable for rollback.
    """

    history: tuple[ttnn.Tensor, ...]
    recurrent: ttnn.Tensor


class DeviceGDN:
    """Resident TP2 weights and functional recurrent attention steps."""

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

        self.widths = tuple(width // loader.tp for width in sizes)
        self.qkv_width = sum(self.widths)
        self.z_width = self.widths[-1]
        self.value_heads = self.v_heads // loader.tp
        # Each projection starts on a whole tile column on each chip.
        self.gate_width = (self.value_heads + 31) // 32 * 32

        def head_shards(w, widths):
            return zip(
                *(part.chunk(loader.tp) for part in w.split(widths)), strict=True
            )

        def packed_input():
            qkv = weights.tensor(prefix + ".in_proj_qkv.weight")
            z, a, b = (
                weights.tensor(prefix + ".in_proj_" + name + ".weight").chunk(loader.tp)
                for name in ("z", "a", "b")
            )
            return torch.cat(
                [
                    torch.cat(
                        (
                            *local,
                            z_chip,
                            *(
                                torch.nn.functional.pad(
                                    gate, (0, 0, 0, self.gate_width - self.value_heads)
                                )
                                for gate in (a_chip, b_chip)
                            ),
                        )
                    )
                    for local, z_chip, a_chip, b_chip in zip(
                        head_shards(qkv, sizes), z, a, b, strict=True
                    )
                ]
            ).T.contiguous()[None, None]

        self.input = put("packed_input", packed_input, ttnn.bfloat8_b, 3)
        self.out = put(
            "out",
            lambda: weights.tensor(prefix + ".out_proj.weight").T.contiguous()[
                None, None
            ],
            ttnn.bfloat8_b,
            2,
        )

        def conv_tap(tap):
            w = weights.tensor(prefix + ".conv1d.weight")[:, 0, tap]
            return torch.cat(
                [torch.cat(local) for local in head_shards(w, sizes)]
            ).reshape(1, 1, 1, -1)

        self.conv = tuple(
            put(f"packed_conv_{tap}", lambda tap=tap: conv_tap(tap), shard_dim=3)
            for tap in range(self.kernel)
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
        self.qk_norm = put(
            "qk_l2_scale",
            lambda: torch.full((1, 1, 1, self.k_dim), self.k_dim**-0.5),
            ttnn.float32,
        )
        self.norm = put(
            "norm", lambda: weights.tensor(prefix + ".norm.weight").reshape(1, 1, 1, -1)
        )

    def _upload(self, value, dim):
        return ttnn.from_torch(
            value.contiguous(),
            device=self.mesh,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=dim),
        )

    def initial_state(self):
        """Allocate a fresh state for one independent sequence."""
        history = torch.zeros(
            1, self.qkv_width * self.loader.tp, self.kernel - 1, dtype=torch.bfloat16
        )
        recurrent = torch.zeros(1, self.v_heads, self.k_dim, self.v_dim)
        return self.import_state(history, recurrent)

    def import_state(self, history: torch.Tensor, recurrent: torch.Tensor) -> GDNState:
        """Move the most recent convolution taps and recurrent state onto the mesh."""
        tp = self.loader.tp
        retained = history[..., -(self.kernel - 1) :].transpose(-2, -1)
        split = retained.split(tuple(width * tp for width in self.widths), dim=-1)
        chips = zip(*(plane.chunk(tp, dim=-1) for plane in split), strict=True)
        packed = torch.cat([torch.cat(chip, dim=-1) for chip in chips], dim=-1)
        return GDNState(
            tuple(self._upload(row.reshape(1, 1, 1, -1), 3) for row in packed[0]),
            self._upload(recurrent, 1),
        )

    def export_state(self, state: GDNState) -> tuple[torch.Tensor, torch.Tensor]:
        """Move state back to the Transformers host cache layout."""

        def download(tensor, dim):
            return ttnn.to_torch(
                tensor, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=dim)
            )

        packed = torch.cat([download(tap, 3) for tap in state.history], dim=-2)[0]
        parts = zip(
            *(
                part.split(self.widths, dim=-1)
                for part in packed.chunk(self.loader.tp, dim=-1)
            ),
            strict=True,
        )
        history = torch.cat(
            [torch.cat(columns, dim=-1) for columns in parts], dim=-1
        ).transpose(-2, -1)
        # Host causal convolution retains an extra oldest column that the next step discards.
        return torch.nn.functional.pad(history, (1, 0)), download(state.recurrent, 1)

    def __call__(self, hidden, state: GDNState):
        """Consume replicated [1, 1, 1, hidden] and return replicated output and state."""
        if tuple(hidden.shape)[:3] != (1, 1, 1):
            raise ValueError("DeviceGDN accepts one token for one sequence")
        projected = ttnn.matmul(hidden, self.input, compute_kernel_config=HIFI2)
        current = self._columns(projected, 0, self.qkv_width)
        conv = convolve(current, state.history, self.conv)
        local, recurrent = self._step(projected, conv, state.recurrent)
        return self._output(local), GDNState((*state.history[1:], current), recurrent)

    def verify(self, hidden, state: GDNState):
        """Verify two tokens together and return the state after each token."""
        if tuple(hidden.shape)[:3] != (1, 1, 2):
            raise ValueError(
                "DeviceGDN verification requires two tokens for one sequence"
            )
        projection = ttnn.matmul(hidden, self.input, compute_kernel_config=HIFI2)
        qkv = self._columns(projection, 0, self.qkv_width)
        first, second = (
            ttnn.slice(qkv, [0, 0, i, 0], [1, 1, i + 1, self.qkv_width])
            for i in range(2)
        )
        history = (*state.history, first, second)
        conv = convolve(qkv, state.history, self.conv)
        local, states = self._step(projection, conv, state.recurrent)
        shape = [self.value_heads, self.k_dim, self.v_dim]
        recurrent = [
            ttnn.reshape(
                ttnn.slice(states, [0, i, 0, 0, 0], [1, i + 1, *shape]),
                (1, *shape),
            )
            for i in range(2)
        ]
        return self._output(local), (
            GDNState(history[1:-1], recurrent[0]),
            GDNState(history[2:], recurrent[1]),
        )

    def _output(self, local):
        partial = ttnn.matmul(local, self.out, compute_kernel_config=HIFI2)
        return all_reduce(self.place, partial)

    @staticmethod
    def _columns(x, first, count):
        return ttnn.slice(x, [0, 0, 0, first], [1, 1, x.shape[2], first + count])

    def _step(self, projection, conv, state):
        rows = projection.shape[2]
        columns = self._columns
        q_width, k_width, v_width = self.widths
        q = columns(conv, 0, q_width)
        k = columns(conv, q_width, k_width)
        v = columns(conv, q_width + k_width, v_width)

        def heads(x, count, dim):
            return ttnn.reshape(x, (1, rows, count, dim))

        gate_start = self.qkv_width + self.z_width
        a = (
            ttnn.typecast(
                columns(projection, gate_start, self.value_heads), ttnn.float32
            )
            + self.dt
        )
        beta = ttnn.sigmoid(
            columns(projection, gate_start + self.gate_width, self.value_heads)
        )
        g = ttnn.reshape(
            ttnn.neg(self.decay * ttnn.softplus(a)), (1, rows, self.value_heads)
        )
        beta = ttnn.reshape(beta, (1, rows, self.value_heads))
        core, recurrent = recurrent_step(
            heads(q, self.k_heads // 2, self.k_dim),
            heads(k, self.k_heads // 2, self.k_dim),
            heads(v, self.value_heads, self.v_dim),
            g,
            beta,
            state,
            norm_weight=self.qk_norm,
            per_token=rows == 2,
        )
        z = heads(
            columns(projection, self.qkv_width, self.z_width),
            self.value_heads,
            self.v_dim,
        )
        core32 = ttnn.typecast(core, ttnn.float32)
        normalized = ttnn.typecast(
            ttnn.rms_norm(core32, epsilon=self.eps, compute_kernel_config=HIFI3),
            core.dtype,
        )
        gated = normalized * self.norm * self.output_gate(z)
        flat = ttnn.reshape(gated, (1, 1, rows, self.value_heads * self.v_dim))
        return flat, recurrent
