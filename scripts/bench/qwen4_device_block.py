"""Measure one checkpoint GDN decoder block with decode state on the N300d."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import ttnn
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextDecoderLayer

from tt_models.common.mesh import open_n300
from tt_models.models.gemma4.common import WeightLoader
from tt_models.models.qwen4.checkpoint import Weights
from tt_models.models.qwen4.device_block import DeviceBlock
from tt_models.models.qwen4.device_gdn import GDNState
from tt_models.models.qwen4.experts import DeviceExperts


def overwrite(state: GDNState, replacement: GDNState) -> None:
    """Commit recurrent and convolution state into the trace's fixed buffers."""
    for src, dst in zip(replacement.history, state.history, strict=True):
        ttnn.copy(src, dst)
    ttnn.copy(replacement.recurrent, state.recurrent)


def measure(mesh, fn, count: int) -> dict[str, float]:
    """Measure synchronized wall time without host tensor transfers."""
    samples = []
    for _ in range(count):
        start = time.perf_counter()
        fn()
        ttnn.synchronize_device(mesh)
        samples.append((time.perf_counter() - start) * 1e6)
    return {"median_us": statistics.median(samples), "min_us": min(samples)}


def measure_trace(mesh, fn) -> dict[str, float]:
    """Measure a warmed subsection with the same trace timing as the block."""
    fn()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    output = fn()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        return measure(
            mesh, lambda: ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False), 80
        )
    finally:
        ttnn.release_trace(mesh, trace)
        del output


def benchmark(mesh, snapshot: Path, cache_dir: Path, tokens: int, blocks: int) -> dict:
    """Compare a decoder block with BF16 and time a stateful trace replay."""
    cfg = Qwen4ExpTextConfig.from_dict(
        json.loads((snapshot / "config.json").read_text())["text_config"]
    )
    ckpt = Weights(snapshot)
    loader = WeightLoader(mesh, cache_dir)
    op = DeviceExperts.program(mesh, cfg)
    indices = (0,) if blocks == 1 else (4, 5, 6)
    references = []
    devices = []
    for index in indices:
        prefix = f"model.language_model.layers.{index}"
        with torch.device("meta"):
            reference = Qwen4ExpTextDecoderLayer(cfg, index)
        reference.load_state_dict(
            {name: ckpt.tensor(f"{prefix}.{name}") for name in reference.state_dict()},
            assign=True,
        )
        reference.eval()
        references.append(reference)
        reference_experts = reference.get_submodule("mlp.experts")
        reference.set_submodule(
            "mlp.experts", DeviceExperts(op, loader, ckpt, prefix + ".mlp.experts")
        )
        devices.append(DeviceBlock(loader, ckpt, index, cfg, reference))
        reference.set_submodule("mlp.experts", reference_experts)
    resident = devices[0]

    def step(x, states):
        for device, state in zip(devices, states, strict=True):
            x, _, next_state = device(x, state)
            overwrite(state, next_state)
        return x

    width = cfg.hidden_size * cfg.hc_count
    inputs = torch.randn(6, 1, tokens, width, dtype=torch.bfloat16) * 0.1
    x = resident.upload(inputs[0])
    states = [device.gdn.initial_state() for device in devices]
    step(x, states)
    eager = measure(mesh, lambda: step(x, states), 20)

    initial = [device.gdn.initial_state() for device in devices]
    eager_state = initial.copy()
    eager_outputs = []
    host_outputs = []
    host_cache = DynamicCache(config=cfg)
    for hidden in inputs:
        expected = hidden
        eager_out = resident.upload(hidden)
        for i, (device, reference) in enumerate(zip(devices, references, strict=True)):
            expected = reference(expected, None, cache=host_cache)
            eager_out, _, eager_state[i] = device(eager_out, eager_state[i])
        host_outputs.append(expected.float())
        eager_outputs.append(resident.download(eager_out).float())
        eager_out.deallocate()
    del eager_state

    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    out = step(x, states)
    ttnn.end_trace_capture(mesh, trace, cq_id=0)

    try:
        # Keep eager allocations outside the lifetime of the trace's scratch addresses.
        for state, fresh in zip(states, initial, strict=True):
            overwrite(state, fresh)

        def replay():
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)

        errors = []
        relative = []
        for hidden, expected, eager_result in zip(
            inputs, host_outputs, eager_outputs, strict=True
        ):
            ttnn.copy_host_to_device_tensor(resident.upload(hidden, on_device=False), x)
            replay()
            actual = resident.download(out).float()
            torch.testing.assert_close(actual, eager_result, atol=0, rtol=0)
            error = actual - expected
            errors.append(error.abs().max().item())
            relative.append((error.norm() / expected.norm()).item())
        result = {
            "tokens_per_step": tokens,
            "layers": list(indices),
            "eager": eager,
            "trace": measure(mesh, replay, 80),
            "max_abs_error": max(errors),
            "mean_relative_l2": statistics.mean(relative),
        }
    finally:
        ttnn.release_trace(mesh, trace)

    if blocks != 1:
        return result
    state = states[0]
    h, _ = resident.attn_mix.mix(x)

    def mix_and_inject():
        mixed, injection = resident.attn_mix.mix(x)
        return resident.attn_mix.inject(mixed, injection)

    def advance():
        activation, _, next_state = resident.attention(h, state)
        overwrite(state, next_state)
        return activation

    result["sections"] = {
        "one_residual": measure_trace(mesh, mix_and_inject),
        "gdn_with_commit": measure_trace(mesh, advance),
        "moe": measure_trace(mesh, lambda: resident.moe(h)),
    }
    return result


def main() -> None:
    """Run the checkpoint block benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--blocks", type=int, choices=(1, 3), default=1)
    parser.add_argument("--tokens", type=int, choices=(1, 2), default=1)
    parser.add_argument("--cache-root", type=Path, default=Path("cache/qwen4"))
    args = parser.parse_args()
    cache = args.cache_root / args.snapshot.name / "expert-silu-bfp4-v1"
    cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(34)
    with torch.inference_mode(), open_n300(trace_region_size=64 * 2**20) as mesh:
        print(
            json.dumps(benchmark(mesh, args.snapshot, cache, args.tokens, args.blocks))
        )


if __name__ == "__main__":
    main()
