"""Estimate per-decode-step DRAM traffic for Inkling 2 Mini on N300d."""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from typing import TypedDict, cast

TILE = 32
BFP4 = 576
BFP8 = 1088
BF16 = 2048
PEAK_BYTES_S = 288e9
RATE = 120


class Tensor(TypedDict):
    dtype: str
    shape: list[int]
    data_offsets: list[int]


class LoopConfig(TypedDict):
    core_start: int
    core_end: int
    num_passes: int


class TextConfig(TypedDict):
    loop_config: LoopConfig
    num_hidden_layers: int
    n_routed_experts: int
    num_experts_per_tok: int
    local_layer_ids: list[int]
    swa_num_key_value_heads: int
    num_key_value_heads: int
    swa_head_dim: int
    head_dim: int
    sliding_window_size: int
    hidden_size: int


def load_header(path: Path) -> dict[str, Tensor]:
    with path.open("rb") as shard:
        length = int.from_bytes(shard.read(8), "little")
        if not 0 < length < 4 * 1024 * 1024:
            raise ValueError("Expected the checkpoint's leading safetensors header")
        header = cast("dict[str, Tensor]", json.loads(shard.read(length)))
        header.pop("__metadata__", None)
        return header


def tile_bytes(rows: int, cols: int, per_tile: int) -> int:
    return ceil(rows / TILE) * ceil(cols / TILE) * per_tile


def expert_bytes(name: str, tensor: Tensor, cfg: TextConfig) -> int:
    experts, rows, cols = tensor["shape"]
    dtype = tensor["dtype"]
    if dtype not in ("U8", "F8_E4M3") or experts != cfg["n_routed_experts"]:
        raise ValueError(f"Unexpected expert layout for {name}")
    if dtype == "U8":
        cols *= 2
    size = BFP4 if dtype == "U8" else BFP8
    if name.endswith("w13_weight"):
        # Split alternating gate and up rows, then shard intermediate channels.
        count = 2 * tile_bytes(rows // 4, cols, size)
    else:
        count = tile_bytes(rows, cols // 2, size)
    return cfg["num_experts_per_tok"] * count


def read_bytes(
    header: dict[str, Tensor], cfg: TextConfig, context: int, packed_dense: bool
) -> dict[str, int]:
    loop = cfg["loop_config"]
    prefix = "model.llm."
    visits = Counter(range(cfg["num_hidden_layers"]))
    for i in range(loop["core_start"], loop["core_end"]):
        visits[i] += loop["num_passes"] - 1
    totals: Counter[str] = Counter()
    for i, n in visits.items():
        root = f"{prefix}layers.{i}."
        for k, v in header.items():
            if not k.startswith(root):
                continue
            name, dims = k[len(root) :], v["shape"]
            if name in ("mlp.experts.w13_weight", "mlp.experts.w2_weight"):
                totals["routed experts"] += n * expert_bytes(name, v, cfg)
            elif name.startswith("mlp.experts."):
                continue  # original scale tensors are absorbed into TT tiles
            elif name in {
                "attn.gate_attn.weight",
                "attn.wq_du.weight",
                "attn.wr_du.weight",
                "attn.wk_dv.weight",
                "attn.wv_dv.weight",
                "attn.wo_ud.weight",
            }:
                rows, cols = dims
                rows, cols = (
                    (rows, cols // 2)
                    if name == "attn.wo_ud.weight"
                    else (rows // 2, cols)
                )
                totals["sharded projections"] += n * tile_bytes(
                    rows, cols, BFP8 if packed_dense else BF16
                )
            else:
                # Treat other per-layer tensors as replicated BF16/FP32 payload.
                a, b = v["data_offsets"]
                totals["other layer tensors"] += n * (b - a)
        local = i in cfg["local_layer_ids"]
        heads = cfg["swa_num_key_value_heads" if local else "num_key_value_heads"] // 2
        dim = cfg["swa_head_dim" if local else "head_dim"]
        length = min(context, cfg["sliding_window_size"]) if local else context
        totals["KV scan BF16"] += n * 2 * length * heads * dim * 2
    head_rows, head_cols = header[prefix + "unembed.weight"]["shape"]
    totals["output head"] += tile_bytes(
        head_rows // 2, head_cols, BFP8 if packed_dense else BF16
    )
    totals["one embedding row"] = cfg["hidden_size"] * 2
    for k, v in header.items():
        if k.startswith(prefix) and (
            "attn_res." in k or "middle_cycle_cross_pass" in k
        ):
            # These small vectors are not a second copy per loop. Read them at
            # most once in the same illustrative budget; reuse can be cache-local.
            a, b = v["data_offsets"]
            totals["other text weights"] += b - a
    return dict(totals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("shard_header", type=Path)
    parser.add_argument("--context", type=int, default=4096)
    args = parser.parse_args()
    if args.context < 1:
        parser.error("--context must be at least one token")
    header = load_header(args.shard_header)
    cfg = json.loads(args.config.read_bytes())
    if cfg["architectures"] != ["Inkling2LoopForConditionalGeneration"]:
        parser.error("expected Inkling 2 Mini metadata")
    print(
        f"Batch 1, context {args.context}, TP=2. Each counted weight is loaded once per visit."
    )
    for packed_dense in (False, True):
        rows = read_bytes(
            header, cast("TextConfig", cfg["text_config"]), args.context, packed_dense
        )
        total = sum(rows.values())
        print(f"\nDense/head {'BFP8' if packed_dense else 'BF16'}")
        for k, n in rows.items():
            print(f"{k:>20}: {n / 1e9:.6f} GB/chip")
        print(
            f"total {total / 1e9:.3f} GB/chip; {total * RATE / 1e9:.1f} GB/s at {RATE} tok/s"
        )
        print(f"transfer-only time at 288 GB/s: {total / PEAK_BYTES_S * 1000:.2f} ms")
        print(f"transfer-only time at 196 GB/s: {total / 196e9 * 1000:.2f} ms")


if __name__ == "__main__":
    main()
