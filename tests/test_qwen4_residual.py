"""Compare device mixing and injection with original BF16 checkpoint weights."""

import json
from pathlib import Path

import pytest
import torch
import ttnn
from huggingface_hub import snapshot_download
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual

from tt_models.common.mesh import open_n300
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.residual import GatedResidual

pytestmark = pytest.mark.device


def test_gated_residual_checkpoint():
    snapshot = Path(
        snapshot_download(
            "Qwen/Qwen4-35B-A3B",
            revision="e45bb9529f2e6c3f4c2c91984926a3e1619f296d",
            local_files_only=True,
        )
    )
    config = Qwen4ExpTextConfig.from_dict(
        json.loads((snapshot / "config.json").read_bytes())["text_config"]
    )
    weights = Weights(snapshot)
    prefix = "model.language_model.layers.0.attn_hyper_connection."
    with torch.device("meta"):
        reference = Qwen4ExpTextGatedResidual(config)
    reference.load_state_dict(
        {name: weights.tensor(prefix + name) for name in reference.state_dict()},
        assign=True,
    )
    reference.eval()
    torch.manual_seed(9)
    residual = torch.randn(
        1, 1, 3, config.hc_count * config.hidden_size, dtype=torch.bfloat16
    )
    block = torch.randn(1, 1, 3, config.hidden_size, dtype=torch.bfloat16)
    with torch.inference_mode():
        expected, original, injection = reference(residual)
        expected_residual = original + (
            block.unsqueeze(-2) * injection.unsqueeze(-1)
        ).flatten(-2)
    with open_n300() as mesh:

        def upload(x):
            return ttnn.from_torch(
                x,
                device=mesh,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        def download(x):
            return ttnn.to_torch(x, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))[
                :1
            ]

        mixer = GatedResidual(mesh, reference, eps=config.rms_norm_eps)
        mixed, state = mixer.mix(upload(residual))
        actual_residual = mixer.inject(upload(block), state)
        torch.testing.assert_close(
            download(mixed).float(), expected.float(), atol=0.08, rtol=0.05
        )
        torch.testing.assert_close(
            download(actual_residual).float(),
            expected_residual.float(),
            atol=0.08,
            rtol=0.05,
        )
