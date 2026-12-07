"""Read-only tensor mappings for the Qwen4 BF16 checkpoint."""

import json
import struct
from pathlib import Path

import numpy as np
import torch


class Weights:
    """Map only the tensor requested. The OS can reclaim clean pages between layers."""

    def __init__(self, snapshot: Path):
        self.snapshot = snapshot
        self.files = json.loads(
            (snapshot / "model.safetensors.index.json").read_bytes()
        )["weight_map"]
        self.headers = {}

    def tensor(self, name: str) -> torch.Tensor:
        path = self.snapshot / self.files[name]
        if path not in self.headers:
            with path.open("rb") as stream:
                (length,) = struct.unpack("<Q", stream.read(8))
                self.headers[path] = 8 + length, json.loads(stream.read(length))
        base, header = self.headers[path]
        field = header[name]
        dtype, view = {
            "BF16": ("<u2", torch.bfloat16),
            "F32": ("<f4", torch.float32),
            "I64": ("<i8", torch.int64),
        }[field["dtype"]]
        start, end = field["data_offsets"]
        mapped = np.memmap(
            path,
            mode="r",
            dtype=dtype,
            offset=base + start,
            shape=tuple(field["shape"]),
        )
        if mapped.nbytes != end - start:
            raise ValueError(f"Incorrect tensor size for {name}")
        return torch.from_numpy(mapped).view(view)
