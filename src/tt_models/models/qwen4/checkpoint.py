"""Copy-on-write tensor mappings for the Qwen4 BF16 checkpoint."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from huggingface_hub import snapshot_download

from tt_models.common.checkpoint import TensorIndex

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def snapshot_path(cfg: ModelConfig) -> Path:
    path = Path(cfg.model)
    if path.is_dir():
        return path.resolve()
    return Path(
        snapshot_download(cfg.model, revision=cfg.revision, local_files_only=True)
    )


def cache_revision(snapshot: Path) -> str:
    path = snapshot.resolve()
    name = path.name
    if len(name) == 40 and all(c in "0123456789abcdef" for c in name):
        return name
    return sha256(str(path).encode()).hexdigest()


class Weights(TensorIndex):
    """Map only the tensor requested. The OS can reclaim clean pages between layers."""

    def tensor(self, name: str) -> torch.Tensor:
        path, offset, size, dtype, shape = self.region(name)
        # PyTorch needs writable storage. Only modified pages get private copies.
        mapped = np.memmap(path, mode="c", dtype=np.uint8, offset=offset, shape=(size,))
        return torch.from_numpy(mapped).view(dtype).reshape(shape)
