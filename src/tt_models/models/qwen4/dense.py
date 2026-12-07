"""Optional fit-once INT8 host projections for Qwen4 inference."""

from threading import Lock
from typing import Any, cast

import torch
import torch.ao.nn.quantized.dynamic


class _Dense(torch.nn.Module):
    """Pack one selected projection on first use, then retain it for inference."""

    def __init__(self, linear, lock):
        super().__init__()
        self.linear = linear
        self.packed = None
        self.lock = lock

    def forward(self, x):
        with self.lock:
            if self.packed is None:
                weight = self.linear.weight
                # A meta module avoids allocating an unused, randomly initialized matrix.
                source = torch.nn.Linear(
                    weight.shape[1],
                    weight.shape[0],
                    bias=self.linear.bias is not None,
                    device="meta",
                )
                source.weight = torch.nn.Parameter(
                    weight.detach().float(), requires_grad=False
                )
                if self.linear.bias is not None:
                    source.bias = torch.nn.Parameter(
                        self.linear.bias.detach().float(), requires_grad=False
                    )
                cast(
                    "Any", source
                ).qconfig = torch.ao.quantization.per_channel_dynamic_qconfig
                self.packed = torch.ao.nn.quantized.dynamic.Linear.from_float(source)
        return self.packed(x.float()).to(x.dtype)


def configure_dense(
    model: torch.nn.Module, *, cache_bytes: int = 512 * 1024 * 1024
) -> int:
    """Reserve an estimated packed-weight budget for a fixed projection subset.

    Select only shapes whose checkpoint microbenchmarks favored INT8, in order:
    GDN output, hyperconnection up projection, shared-expert down projection,
    then GDN QKV and output-gate input projections.
    Pack each selected layer once on first use and keep it resident; all other
    layers retain BF16. Packing temporarily allocates FP32 and quantized copies
    of one projection. The reservation includes conservative per-row and kernel
    padding, but PyTorch does not expose the actual packed allocation size.
    Original weights remain mapped. Call only for inference on a CPU model.
    """
    if cache_bytes < 0:
        raise ValueError("cache_bytes must be nonnegative")
    candidates = []
    priorities = {
        ("linear_attn", "out_proj"): 0,
        ("attn_hyper_connection", "input_mix_weight_up"): 1,
        ("mlp_hyper_connection", "input_mix_weight_up"): 1,
        ("shared_expert", "down_proj"): 2,
        ("linear_attn", "in_proj_qkv"): 3,
        ("linear_attn", "in_proj_z"): 4,
    }
    for name, parent in list(model.named_modules()):
        if isinstance(parent, _Dense):
            continue
        parts = name.split(".")
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, torch.nn.Linear):
                continue
            priority = priorities.get((parts[-1], child_name))
            if priority is None:
                continue
            if child.weight.device.type != "cpu":
                raise ValueError(f"{name}.{child_name} must be on CPU")
            # FBGEMM's opaque allocation cannot be queried; round both matrix
            # dimensions up and reserve extra row metadata and kernel overhead.
            rows, cols = child.weight.shape
            size = (
                ((rows + 63) // 64 * 64) * ((cols + 63) // 64 * 64) + rows * 64 + 65536
            )
            candidates.append((priority, name, child_name, parent, child, size))
    count = 0
    lock = Lock()
    for _, _, child_name, parent, child, size in sorted(
        candidates, key=lambda c: (c[0], c[1])
    ):
        if size <= cache_bytes:
            setattr(parent, child_name, _Dense(child, lock))
            cache_bytes -= size
            count += 1
    return count
