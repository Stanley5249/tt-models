"""Lazy access to the Gemma 4 text weights in a HF snapshot.

The full BF16 checkpoint (about 52 GB) does not fit in host RAM, so tensors
are read one at a time. The 50 GB shard cannot be mmapped either: with the
kernel's heuristic overcommit, safetensors' private mapping larger than RAM
fails with ENOMEM. So the header is parsed here and each tensor is read with
a plain `readinto` at its offset.
"""

import hashlib
from functools import cached_property
from pathlib import Path
from typing import Protocol

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from tt_models.common.checkpoint import TensorIndex

DEFAULT_MODEL = "google/gemma-4-26B-A4B-it"
QAT_MODEL = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
# The revision that the cache named "gemma4-26b-qat" was built from.
QAT_REVISION = "f1e06dc520982d9b9edd76859fdb7ab209449949"
TEXT_PREFIX = "model.language_model."


def resolve_snapshot(model: str = DEFAULT_MODEL) -> Path:
    """Return the local snapshot directory, without downloading weights."""
    path = Path(model)
    if path.is_dir():
        return path
    # Only metadata patterns, so a snapshot with weights still downloading resolves too.
    return Path(
        snapshot_download(
            model, local_files_only=True, allow_patterns=["*.json", "*.jinja", "*.md"]
        )
    )


def attention_dims(cfg: Gemma4TextConfig) -> dict[str, tuple[int, int]]:
    """(head_dim, num_kv_heads) per layer type.

    transformers >= 5.15 keeps the global layers' values in per_layer_config
    and refuses the old global attributes, such as cfg.head_dim.
    """
    dims = {}
    assert cfg.layer_types is not None
    assert cfg.per_layer_config is not None
    for i, kind in enumerate(cfg.layer_types):
        layer = cfg.per_layer_config[i]
        dims.setdefault(kind, (layer.head_dim, layer.num_key_value_heads))
    return dims


def cache_name(root: Path) -> str:
    """Name of a snapshot's device weight cache.

    The original QAT snapshot keeps the original name,
    so existing caches stay valid. Any other directory gets its name and a
    hash of its resolved path, which includes the revision of a HF snapshot,
    because a cache hit never reads the checkpoint again.
    """
    path = root.resolve()
    repo = "models--" + QAT_MODEL.replace("/", "--")
    if path.parts[-3:] == (repo, "snapshots", QAT_REVISION):
        return "gemma4-26b-qat"
    digest = hashlib.sha256(str(path).encode()).hexdigest()[:12]
    return f"{path.name}-{digest}"


class WeightSource(Protocol):
    """Provide the configuration and weights used by the device model."""

    cache_name: str  # names the device weight cache; distinct per set of weights

    @property
    def config(self) -> Gemma4TextConfig:
        """Return the text configuration."""
        ...

    def get(self, name: str) -> torch.Tensor:
        """Read a weight by its name relative to the text model."""
        ...


class Checkpoint(TensorIndex):
    """Read config and tensors from a Gemma 4 checkpoint."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        """Resolve the snapshot and index its tensor shards."""
        super().__init__(resolve_snapshot(model))
        self.cache_name = cache_name(self.root)

    @cached_property
    def config(self) -> Gemma4TextConfig:
        """The text config (Gemma4TextConfig)."""
        config = AutoConfig.from_pretrained(self.root).get_text_config()
        assert isinstance(config, Gemma4TextConfig)
        return config

    def _read(self, key: str) -> torch.Tensor:
        path, offset, size, dtype, shape = self.region(key)
        buf = bytearray(size)
        with path.open("rb") as f:
            f.seek(offset)
            if f.readinto(buf) != size:
                raise EOFError(f"Truncated tensor {key} in {path}")
        return torch.frombuffer(buf, dtype=dtype).reshape(shape)

    def get(self, name: str) -> torch.Tensor:
        """Read one text-model tensor by its name below `model.language_model.`."""
        full = TEXT_PREFIX + name
        return self._read(full)

    def layer(self, idx: int) -> dict[str, torch.Tensor]:
        """All tensors of decoder layer `idx`, keyed relative to the layer."""
        prefix = f"{TEXT_PREFIX}layers.{idx}."
        return {
            key[len(prefix) :]: self._read(key)
            for key in self.weight_map
            if key.startswith(prefix)
        }
