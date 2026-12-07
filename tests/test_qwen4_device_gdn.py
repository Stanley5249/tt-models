"""Compare a checkpoint GDN layer, including sequence state and rollback."""

import json
from pathlib import Path

import pytest
import torch
import ttnn
from huggingface_hub import snapshot_download
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedDeltaNet

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.common import WeightLoader
from tt_models.models.gemma4.ops.placement import Placement
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.device_gdn import DeviceGDN

pytestmark = pytest.mark.device


def test_checkpoint_gdn_steps(tmp_path):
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
    assert config.layer_types is not None
    layer = next(
        i for i, kind in enumerate(config.layer_types) if kind == "linear_attention"
    )
    prefix = f"model.language_model.layers.{layer}.linear_attn"
    weights = Weights(snapshot)
    reference = Qwen4ExpTextGatedDeltaNet(config, layer).bfloat16().eval()
    reference.load_state_dict(
        {key: weights.tensor(prefix + "." + key) for key in reference.state_dict()}
    )
    torch.manual_seed(47)
    tokens = torch.randn(3, 1, config.hidden_size, dtype=torch.bfloat16)
    cache = DynamicCache(config=config)
    with torch.inference_mode(), open_n300() as mesh:
        device = DeviceGDN(
            WeightLoader(mesh, tmp_path), weights, prefix, config, Placement(mesh)
        )
        state = device.initial_state()
        for token in tokens:
            expected = reference(token[None], cache=cache)
            inputs = ttnn.from_torch(
                token[None, None],
                device=mesh,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
            actual, state = device(inputs, state)
            result = ttnn.to_torch(
                actual, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)
            )[0, 0]
            torch.testing.assert_close(
                result.float(), expected[0].float(), atol=0.08, rtol=0.12
            )
