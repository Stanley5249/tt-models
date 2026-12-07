"""Compare a checkpoint GDN layer, including sequence state and rollback."""

import json
from copy import deepcopy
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
from tt_models.models.qwen4.gdn_cache import DeviceGDNCache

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

        def upload(token):
            return ttnn.from_torch(
                token,
                device=mesh,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        def check(actual, expected):
            result = ttnn.to_torch(
                actual, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)
            )[0]
            torch.testing.assert_close(
                result.float(), expected.float(), atol=0.08, rtol=0.12
            )

        expected = reference(tokens[0][None], cache=cache)
        actual, state = device(upload(tokens[0][None, None]), state)
        check(actual, expected)
        history = cache.get_conv_state(layer)
        recurrent = cache.get_recurrent_state(layer)
        assert history is not None
        assert recurrent is not None
        state = device.import_state(history, recurrent)
        restored_history, restored_recurrent = device.export_state(state)
        torch.testing.assert_close(
            restored_history[..., 1:], history[..., 1:], atol=0, rtol=0
        )
        torch.testing.assert_close(restored_recurrent, recurrent, atol=0, rtol=0)

        expected = reference(tokens[1][None], cache=cache)
        # Run a tentative second token and retain the state after the first.
        batch = torch.cat((tokens[1], tokens[0]), dim=0)
        actual, (accepted, complete) = device.verify(upload(batch[None, None]), state)
        check(ttnn.slice(actual, [0, 0, 0, 0], [1, 1, 1, config.hidden_size]), expected)

        accepted_pair = deepcopy(cache)
        expected_second = reference(tokens[0][None], cache=accepted_pair)
        check(
            ttnn.slice(actual, [0, 0, 1, 0], [1, 1, 2, config.hidden_size]),
            expected_second,
        )
        expected_next = reference(tokens[2][None], cache=accepted_pair)
        next_with_pair, _ = device(upload(tokens[2][None, None]), complete)
        check(next_with_pair, expected_next)

        resident = DeviceGDNCache()
        resident.device_state, resident.accepted_state = complete, accepted
        resident.cumulative_length_linear.fill_(3)
        resident.crop(-1)
        assert resident.device_state is accepted
        assert resident.get_seq_length() == 2

        expected = reference(tokens[2][None], cache=cache)
        actual, _ = device(upload(tokens[2][None, None]), resident.device_state)
        check(actual, expected)
