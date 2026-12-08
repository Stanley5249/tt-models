"""Host-side Qwen4 bigram/trigram embedding lookup from the original BF16 snapshot."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tt_models.models.qwen4.checkpoint import Weights


class HostPLE:
    """Map BF16 rows read-only, or build and map a compact rowwise signed INT4 cache."""

    def __init__(self, snapshot: Path, *, cache_dir: Path | None = None):
        config = json.loads((snapshot / "config.json").read_bytes())["text_config"]
        (layer_number,) = config["ple_layer_ids"]
        prefix = f"model.language_model.layers.{layer_number - 1}.ple.ple_embedding."
        self.eos = int(config["eos_token_id"])
        weights = Weights(snapshot)

        def metadata(name: str):
            return weights.tensor(prefix + name).long().numpy().reshape(-1)

        self.multipliers = metadata("layer_multipliers")
        self.moduli = metadata("ngram_heads_vocab_sizes")
        self.offsets = metadata("ngram_heads_offsets")
        self.heads = config["heads_per_ngram"]
        if (
            config["ngram_size"] != 3
            or self.multipliers.size != 3
            or self.moduli.size != 2 * self.heads
            or self.offsets.size != self.moduli.size
        ):
            raise ValueError("Expected Qwen4 bigram/trigram embedding metadata")
        self.width = config["ple_embed_dim"] // self.moduli.size
        self.parts: list[np.ndarray] = []
        self.compact: np.ndarray | None = None
        # The BF16 rows do not fit in memory. A row from the disk takes a read of its own, so the
        # rows of a lookup are announced first, and the disk reads them in parallel.
        self.files: dict[Path, int] = {}
        self.starts: list[
            tuple[int, int]
        ] = []  # (file descriptor, byte offset) of every part

        source_files = set()
        signature = hashlib.sha256(b"qwen4-ple-row-int4-v1")
        for part in range(config["split_ngram_parts"]):
            name = f"{prefix}ngram_embedding.shard_{part}.weight"
            path = snapshot / weights.files[name]
            if path not in source_files:
                source_files.add(path)
                stat = path.stat()
                signature.update(
                    f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()
                )
            tensor = weights.tensor(name)
            if (
                tensor.dtype != torch.bfloat16
                or tensor.ndim != 2
                or tensor.shape[1] != self.width
            ):
                raise ValueError(
                    f"Expected BF16 PLE rows of width {self.width} in {name}"
                )
            self.parts.append(tensor.view(torch.uint16).numpy())
            if path not in self.files:
                self.files[path] = os.open(path, os.O_RDONLY)
            base, header = weights.headers[path]
            self.starts.append(
                (self.files[path], base + header[name]["data_offsets"][0])
            )
        self.ends = np.cumsum([len(part) for part in self.parts])
        if (
            np.any(self.offsets < 0)
            or np.any(self.moduli < 1)
            or np.max(self.offsets + self.moduli) > self.ends[-1]
        ):
            raise ValueError("PLE head ranges exceed the embedding table")

        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache = cache_dir / f"qwen4-ple-int4-{signature.hexdigest()[:20]}.npy"
            dtype = np.dtype([("scale", "<f4"), ("codes", "u1", (self.width // 2,))])
            if self.width % 2:
                raise ValueError("INT4 PLE requires an even row width")
            if not cache.exists():
                self._pack(cache, dtype)
            self.compact = np.load(cache, mmap_mode="r", allow_pickle=False)
            if self.compact.dtype != dtype or self.compact.shape != (self.ends[-1],):
                raise ValueError(f"Invalid packed PLE cache {cache}")
            self.parts.clear()

    def _pack(self, cache: Path, dtype: np.dtype) -> None:
        """Stream small BF16 blocks and publish only the complete packed table."""
        with TemporaryDirectory(dir=cache.parent) as tmp:
            staged = Path(tmp) / cache.name
            packed = np.lib.format.open_memmap(
                staged, mode="w+", dtype=dtype, shape=(int(self.ends[-1]),)
            )
            start = 0
            for part in self.parts:
                for offset in range(0, len(part), 8192):
                    bits = part[offset : offset + 8192].astype(np.uint32) << 16
                    values = bits.view(np.float32)
                    scale = np.max(np.abs(values), axis=1) / 7
                    codes = np.rint(
                        values / np.where(scale != 0, scale, 1)[:, None]
                    ).astype(np.int8)
                    target = packed[start : start + len(values)]
                    target["scale"] = scale
                    target["codes"] = (codes[:, ::2] & 15) | (codes[:, 1::2] << 4)
                    start += len(values)
            packed.flush()
            staged.replace(cache)

    def row_ids(
        self, input_ids: torch.Tensor, history: torch.Tensor | None = None
    ) -> np.ndarray:
        """Hash real tokens in each batch row. History holds its two prior token IDs."""
        if (
            input_ids.ndim != 2
            or input_ids.device.type != "cpu"
            or input_ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("input_ids must be a CPU integer tensor [batch, sequence]")
        ids = input_ids.long().numpy()
        if history is None:
            preceding = np.full((len(ids), 2), self.eos, dtype=np.int64)
        else:
            if (
                history.shape != (len(ids), 2)
                or history.device.type != "cpu"
                or history.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("history must be a CPU integer tensor [batch, 2]")
            preceding = history.long().numpy()
        tokens = np.concatenate((preceding, ids), axis=1)
        previous = tokens[:, 1:-1]
        older = np.where(previous == self.eos, self.eos, tokens[:, :-2])
        bigram = ids * self.multipliers[0] ^ previous * self.multipliers[1]
        trigram = bigram ^ older * self.multipliers[2]
        return (
            np.concatenate(
                (
                    bigram[..., None] % self.moduli[: self.heads],
                    trigram[..., None] % self.moduli[self.heads :],
                ),
                axis=-1,
            )
            + self.offsets
        )

    def lookup(
        self, input_ids: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Gather a [batch, sequence, embedding width] BF16 tensor. Does not advance history."""
        return self.gather(self.row_ids(input_ids, history)).flatten(-2)

    def gather(self, ids: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Return BF16 rows for previously hashed indices, preserving their shape."""
        if isinstance(ids, torch.Tensor):
            ids = ids.numpy()
        if not np.issubdtype(ids.dtype, np.integer):
            raise TypeError("PLE row IDs must be integers")
        if ids.size and (ids.min() < 0 or ids.max() >= self.ends[-1]):
            raise IndexError("PLE row index outside the checkpoint")
        if self.compact is not None:
            rows = self.compact[ids]
            codes = rows["codes"].view(np.int8)
            values = np.empty((*ids.shape, self.width), dtype=np.float32)
            values[..., ::2] = (codes << 4) >> 4
            values[..., 1::2] = codes >> 4
            values *= rows["scale"][..., None]
            return torch.from_numpy(values).to(torch.bfloat16)
        rows = np.empty((*ids.shape, self.width), dtype=np.uint16)
        part_numbers = np.searchsorted(self.ends, ids, side="right")
        firsts = np.concatenate([[0], self.ends[:-1]])
        size = 2 * self.width
        for part, row in zip(part_numbers.flat, ids.flat):
            fd, start = self.starts[part]
            offset = start + int(row - firsts[part]) * size
            os.posix_fadvise(fd, offset, size, os.POSIX_FADV_WILLNEED)
        for part in np.unique(part_numbers):
            selected = part_numbers == part
            rows[selected] = self.parts[part][ids[selected] - firsts[part]]
        return torch.from_numpy(rows).view(torch.bfloat16)
