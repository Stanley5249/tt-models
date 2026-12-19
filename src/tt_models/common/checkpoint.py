"""Index individual tensors without mapping entire safetensors shards."""

import json
import math
import struct
from pathlib import Path
from typing import TypedDict

import torch

_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}


class _TensorInfo(TypedDict):
    data_offsets: list[int]
    dtype: str
    shape: list[int]


class TensorIndex:
    def __init__(self, root: Path):
        self.root = root
        self.weight_map: dict[str, str] = json.loads(
            (root / "model.safetensors.index.json").read_bytes()
        )["weight_map"]
        self._headers: dict[Path, tuple[int, dict[str, _TensorInfo]]] = {}

    def region(self, name: str) -> tuple[Path, int, int, torch.dtype, list[int]]:
        """Shard, absolute byte offset, byte count, dtype and shape of one tensor."""
        path = self.root / self.weight_map[name]
        if path not in self._headers:
            with path.open("rb") as f:
                (length,) = struct.unpack("<Q", f.read(8))
                self._headers[path] = 8 + length, json.loads(f.read(length))
        base, header = self._headers[path]
        field = header[name]
        start, end = field["data_offsets"]
        dtype, shape = _DTYPES[field["dtype"]], field["shape"]
        if start < 0 or end - start != math.prod(shape) * dtype.itemsize:
            raise ValueError(f"Incorrect tensor size for {name}")
        return path, base + start, end - start, dtype, shape

    def read(self, name: str, rows: slice = slice(None)) -> torch.Tensor:
        """Read a tensor, or some of its first dimension, with plain reads."""
        path, offset, size, dtype, shape = self.region(name)
        if rows != slice(None):
            first, last, _ = rows.indices(shape[0])
            stride = size // shape[0]
            offset, size = offset + first * stride, (last - first) * stride
            shape = [last - first, *shape[1:]]
        # A bytearray would be filled with zeros first, which takes longer than the read.
        out = torch.empty(shape, dtype=dtype)
        with path.open("rb", buffering=0) as file:
            file.seek(offset)
            buffer = memoryview(out.view(-1).view(torch.uint8).numpy())
            while buffer:
                if not (count := file.readinto(buffer)):
                    raise EOFError(f"Truncated tensor {name} in {path}")
                buffer = buffer[count:]
        return out
