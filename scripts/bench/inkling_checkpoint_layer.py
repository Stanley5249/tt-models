"""Run one block from Inkling 2 Mini using bounded checkpoint ranges."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast, override

import torch
import ttnn
from safetensors.torch import save_file
from torch import nn
from transformers import AutoConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopExperts,
    Inkling2LoopRMSNorm,
    Inkling2LoopSlidingDecoderLayer,
    get_relative_distance,
)

from tt_models.common.ops.placement import Placement
from tt_models.models.inkling2.attention import enable_attention
from tt_models.models.inkling2.checkpoint import Weights
from tt_models.models.inkling2.hybrid_decoder import RoutedExperts

if TYPE_CHECKING:
    from collections.abc import Sequence

    from transformers.models.inkling2_loop.configuration_inkling2_loop import (
        Inkling2LoopTextConfig,
    )

REV = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
ROOT = f"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/{REV}"
SHARD = ROOT + "/model-00001-of-00001.safetensors"
TOTAL = 19526019168
TOKEN_ID = 42
LAYER = "model.llm.layers.0."
EXPERTS = (24, 26, 19, 99, 93, 63, 124, 69)
EXPERTS_HASH = "2f72979c2839f643d49076786009724ea8458f7bb801bf15c46257f9e5c2bb2f"
DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}

# Match the checkpoint's Transformers 5.25.1 conversion for the first layer.
NAMES = {
    "self_attn.q_proj.linear.weight": "attn.wq_du.weight",
    "self_attn.q_proj.norm.scale": "attn.q_l2_clip.scale",
    "self_attn.k_proj.linear.weight": "attn.wk_dv.weight",
    "self_attn.k_proj.sconv.conv1d.weight": "attn.k_sconv.weight",
    "self_attn.v_proj.linear.weight": "attn.wv_dv.weight",
    "self_attn.v_proj.sconv.conv1d.weight": "attn.v_sconv.weight",
    "self_attn.o_proj.gate_proj.weight": "attn.gate_attn.weight",
    "self_attn.o_proj.linear.weight": "attn.wo_ud.weight",
    "self_attn.sink_proj.weight": "attn.attn_sink_proj.weight",
    "self_attn.relative_position_bias.proj": "attn.rel_logits_proj.proj",
    "self_attn.relative_position_bias.linear.weight": "attn.wr_du.weight",
    "self_attn.relative_position_bias.norm.scale": "attn.rel_l2_clip.scale",
    "mlp.gate.weight": "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias": "mlp.gate.bias",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "mlp_norm.weight",
    "post_attention_convolution.conv1d.weight": "attn_sconv.weight",
    "post_mlp_convolution.conv1d.weight": "mlp_sconv.weight",
}


class Field(TypedDict):
    dtype: str
    shape: list[int]
    data_offsets: tuple[int, int]


def download(path: Path, url: str, size: int, offset: int | None = None) -> None:
    if path.is_file() and path.stat().st_size == size:
        return
    cmd = [
        "curl",
        "-fsSL",
        "--max-time",
        "60",
        "--connect-timeout",
        "25",
        "--max-filesize",
        str(size),
        "-o",
        str(path),
    ]
    partial = path.with_suffix(path.suffix + ".http")
    if offset is not None:
        end = offset + size - 1
        cmd += ["--range", f"{offset}-{end}", "-D", str(partial)]
    subprocess.run([*cmd, "--", url], check=True)  # noqa: S603 -- curl uses a fixed public checkpoint URL.
    if path.stat().st_size != size:
        raise ValueError(f"Wrong byte count for {path.name}")
    if offset is not None:
        expected = f"content-range: bytes {offset}-{offset + size - 1}/{TOTAL}"
        if expected not in partial.read_text().lower():
            raise ValueError(f"Wrong content range for {path.name}")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Slices:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        cfg, head = directory / "config.json", directory / "head.bin"
        download(cfg, ROOT + "/config.json", 2722)
        download(head, SHARD, 524288, 0)
        if (
            sha(cfg)
            != "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
        ):
            raise ValueError("Checkpoint config hash does not match")
        if (
            sha(head)
            != "86128fc7289acd239ea3cde1200da4411cd24921312c81945e05c92e5a9cea34"
        ):
            raise ValueError("Checkpoint header hash does not match")
        with head.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            self.offset = n + 8
            self.header = cast("dict[str, Field]", json.loads(f.read(n)))
        self.header.pop("__metadata__", None)

    def component(
        self, name: str, row: int | None = None
    ) -> tuple[str, int, int, list[int], torch.dtype]:
        field = self.header[name]
        first, last = field["data_offsets"]
        shape = field["shape"]
        path = name
        if row is not None:
            stride = (last - first) // shape[0]
            first += row * stride
            last = first + stride
            shape = [1, *shape[1:]]
            path = name if name == "model.llm.embed.weight" else f"{name}.expert{row}"
        return path, self.offset + first, last - first, shape, DTYPES[field["dtype"]]

    def source(
        self, keys: Sequence[tuple[str, int | None]], expected_hash: str
    ) -> None:
        jobs = sorted(
            {
                (path, start, size)
                for name, row in keys
                for path, start, size, _, _ in [self.component(name, row)]
            }
        )
        if sum(size for _, _, size in jobs) > 56_000_000:
            raise ValueError("Refusing to fetch more than 56 MB in one stage")
        print(
            f"Checking {sum(size for _, _, size in jobs):,} bytes in {len(jobs)} ranges"
        )

        def fetch(job: tuple[str, int, int]) -> None:
            file, offset, size = job
            download(self.directory / file, SHARD, size, offset)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, jobs))
        combined = hashlib.sha256()
        for file, _, _ in jobs:
            combined.update(file.encode())
            combined.update(bytes(1))
            combined.update(bytes.fromhex(sha(self.directory / file)))
        if combined.hexdigest() != expected_hash:
            raise ValueError("Checkpoint range payload hashes do not match")

    def tensor(self, name: str, row: int | None = None) -> torch.Tensor:
        path, _, _, shape, dtype = self.component(name, row)
        return torch.frombuffer(
            bytearray((self.directory / path).read_bytes()), dtype=dtype
        ).reshape(shape)

    def dense(self) -> None:
        keys = [
            (name, None)
            for name in self.header
            if name.startswith(LAYER)
            and (
                ".mlp.experts." not in name or name.endswith(("_amax", "_denominator"))
            )
        ]
        keys += [
            ("model.llm.attn_res.mlp_queries.0", None),
            ("model.llm.embed_norm.weight", None),
            ("model.llm.embed.weight", TOKEN_ID),
        ]
        self.source(
            keys, "f0e12dba8df4805eb4f07974bc2f296856db387e4857848e260a2b648e795eaa"
        )

    def experts(self, *groups: tuple[Sequence[int], str]) -> Weights:
        groups = groups or ((EXPERTS, EXPERTS_HASH),)
        ids = tuple(expert for group, _ in groups for expert in group)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate expert in the requested ranges")
        prefix = LAYER + "mlp.experts."
        names = [
            prefix + part + tail
            for part in ("w13_weight", "w2_weight")
            for tail in ("", "_scale")
        ]
        for group, digest in groups:
            keys = [(name, expert) for name in names for expert in group]
            keys.append(("model.llm.embed.weight", TOKEN_ID))
            self.source(keys, digest)
        selected = {
            name: torch.cat([self.tensor(name, expert) for expert in ids])
            for name in names
        }
        for part in ("w13_weight", "w2_weight"):
            amax = prefix + part + "_amax"
            denominator = prefix + part + "_outer_scale_denominator"
            selected[amax] = self.tensor(amax)[list(ids)]
            selected[denominator] = self.tensor(denominator)
        target = self.directory / "selected"
        target.mkdir(exist_ok=True)
        shard = "experts.safetensors"
        save_file(selected, target / shard)
        (target / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(selected, shard)}), encoding="utf-8"
        )
        return Weights(target)


class RouteProbe(nn.Module):
    ids: tuple[int, ...]

    @override
    def forward(
        self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        self.ids = tuple(ids[0].tolist())
        return torch.zeros_like(x)


class ReferenceExperts(nn.Module):
    def __init__(self, checkpoint: Weights, ids: Sequence[int] = EXPERTS) -> None:
        super().__init__()
        self.weights = {
            expert: checkpoint.expert(0, slot) for slot, expert in enumerate(ids)
        }

    @override
    def forward(
        self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        result = torch.zeros_like(x, dtype=torch.float32)
        for row, (route, scores) in enumerate(zip(ids.tolist(), weights, strict=True)):
            state = x[row : row + 1].float()
            for expert, weight in zip(route, scores, strict=True):
                gate, up, down = self.weights[expert]
                g, u = state @ gate.float().T, state @ up.float().T
                act = (
                    4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
                )
                result[row : row + 1] += weight * (act @ down.float().T)
        self.last = result.to(x.dtype)
        return self.last


class SimExperts(nn.Module):
    def __init__(
        self,
        place: Placement,
        config: Inkling2LoopTextConfig,
        ref: ReferenceExperts,
        dtype: ttnn.DataType,
    ) -> None:
        super().__init__()
        cfg = deepcopy(config)
        self.expert_ids = torch.tensor(tuple(ref.weights))
        cfg.n_routed_experts = len(ref.weights)
        cfg.moe_intermediate_size = 576
        parts = []
        for start in (0, 576):
            sl = slice(start, start + 576)
            with torch.device("meta"):
                source = Inkling2LoopExperts(cfg)
            source.load_state_dict(
                {
                    "gate_up_proj": torch.stack(
                        [torch.cat((g[sl], u[sl])) for g, u, _ in ref.weights.values()]
                    ),
                    "down_proj": torch.stack(
                        [w[:, sl] for _, _, w in ref.weights.values()]
                    ),
                },
                assign=True,
            )
            parts.append(RoutedExperts(source, place, dtype))
        self.parts = nn.ModuleList(parts)

    @override
    def forward(
        self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        # Each selected expert owns one row. Read both partial outputs and sum
        # on CPU instead of using the unavailable dual-chip simulator exchange.
        self.last_ids = ids.tolist()
        is_loaded = ids.reshape(-1, 1) == self.expert_ids
        if not is_loaded.any(dim=1).all():
            raise ValueError(
                f"Router selected an expert outside the loaded slice: {ids}"
            )
        local = is_loaded.int().argmax(dim=1)
        top = ids.shape[-1]
        repeated = x.repeat_interleave(top, dim=0)
        result = torch.zeros_like(x, dtype=torch.float32)
        for part in self.parts:
            out = part(repeated, local[:, None], weights.reshape(-1, 1))
            result += out.float().reshape(x.shape[0], top, -1).sum(dim=1)
        self.last = result.to(x.dtype)
        return self.last


@torch.inference_mode()
def load_fixture(
    slices: Slices,
) -> tuple[Inkling2LoopTextConfig, Inkling2LoopSlidingDecoderLayer, torch.Tensor]:
    slices.dense()
    cfg = cast(
        "Inkling2LoopTextConfig",
        AutoConfig.from_pretrained(slices.directory).get_text_config(),
    )
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        layer = Inkling2LoopSlidingDecoderLayer(cfg, 0).eval()
    probe = RouteProbe()
    layer.mlp.add_module("experts", probe)
    params = {dst: slices.tensor(LAYER + src).float() for dst, src in NAMES.items()}
    params["mlp_input.query"] = slices.tensor(
        "model.llm.attn_res.mlp_queries.0"
    ).float()
    layer.load_state_dict(params, strict=True, assign=True)
    norm = Inkling2LoopRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.load_state_dict(
        {"weight": slices.tensor("model.llm.embed_norm.weight").float()}
    )
    x = norm(slices.tensor("model.llm.embed.weight", TOKEN_ID).float()).unsqueeze(0)
    return cfg, layer, x


@torch.inference_mode()
def run(slices: Slices, dtype: str, *, tt_attention: bool) -> None:
    cfg, layer, x = load_fixture(slices)
    probe = cast("RouteProbe", layer.mlp.experts)
    blocks = x.new_zeros(1, 1, 0, cfg.hidden_size)

    def forward(mesh: ttnn.MeshDevice | None = None) -> torch.Tensor:
        return layer(
            x,
            blocks,
            relative_distance=get_relative_distance(x, None, True),
            position_ids=torch.arange(x.shape[1])[None],
            inkling_tt_mesh=mesh,
        )

    forward()
    if sorted(probe.ids) != sorted(EXPERTS):
        raise ValueError(f"Unexpected first-layer router selection: {probe.ids}")
    print(f"Token {TOKEN_ID}, real experts {probe.ids}")
    ref = ReferenceExperts(slices.experts())
    layer.mlp.add_module("experts", ref)
    expected = forward()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        bridge = SimExperts(Placement(mesh), cfg, ref, getattr(ttnn, dtype))
        layer.mlp.add_module("experts", bridge)
        if tt_attention:
            enable_attention(cfg)
        actual = forward(mesh)
        expert_err = (bridge.last - ref.last).norm() / ref.last.norm()
        block_err = (actual - expected).norm() / expected.norm()
        print(
            f"{dtype}: expert relative L2 {expert_err:.6f}, block relative L2 {block_err:.6f}, "
            f"max |Δhidden| {(actual - expected).abs().max():.6f}"
        )
        if not torch.isfinite(actual).all():
            raise ValueError("Nonfinite output in the simulated block")
        if block_err > 0.04:
            raise ValueError("Block relative L2 exceeded the 4% bring-up smoke limit")
    finally:
        ttnn.close_mesh_device(mesh)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument(
        "--weight-dtype", choices=("bfloat4_b", "bfloat8_b"), default="bfloat8_b"
    )
    parser.add_argument(
        "--tt-attention", action="store_true", help="run token SDPA on TT"
    )
    args = parser.parse_args()
    if not os.environ.get("TT_METAL_SIMULATOR"):
        parser.error("set TT_METAL_SIMULATOR to the single-chip Wormhole library")
    run(Slices(args.scratch), args.weight_dtype, tt_attention=args.tt_attention)


if __name__ == "__main__":
    main()
