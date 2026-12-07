"""Exercise grouped value heads and a speculative fork at real Qwen4 dimensions."""

import pytest
import torch
import ttnn

from tt_models.common.mesh import open_n300
from tt_models.models.qwen4.gdn import gdn_step

pytestmark = pytest.mark.device


def test_gdn_recurrence():
    generator = torch.Generator().manual_seed(17)

    def random(shape):
        return torch.randn(shape, generator=generator)

    def normalized(x):
        return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)

    with open_n300() as mesh:

        def upload(x):
            return ttnn.from_torch(
                x,
                device=mesh,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1),
            )

        def download(x):
            return ttnn.to_torch(x, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=1))

        base = random((1, 32, 128, 128))
        device_base = upload(base)
        state, device_state = base, device_base
        # The last step forks the original state after two tentative tokens.
        for step in range(3):
            if step == 2:
                state, device_state = base, device_base
            q, k, v = [random((1, heads, 1, 128)).bfloat16() for heads in (16, 16, 32)]
            g = -random((1, 32, 1, 1)).abs()
            beta = random(g.shape).sigmoid()
            output, device_state = gdn_step(
                upload(q), upload(k), upload(v), upload(g), upload(beta), device_state
            )
            q, k = [normalized(x.float()).repeat_interleave(2, dim=1) for x in (q, k)]
            state = state * g.exp()
            residual = (v.float() - k @ state) * beta
            state = state + k.transpose(-1, -2) @ residual
            expected = q @ state / 128**0.5
            torch.testing.assert_close(
                download(output).float(), expected, atol=0.004, rtol=0.015
            )
            torch.testing.assert_close(
                download(device_state), state, atol=0.004, rtol=0.015
            )
