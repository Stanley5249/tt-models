"""Tensor-parallel paged QSA decode for the dense causal prefix."""

from dataclasses import dataclass

import torch
import ttnn

from tt_models.models.gemma4.common import HIFI2, HIFI3, all_reduce
from tt_models.models.qwen4.device_block import ResidentBlock
from tt_models.models.qwen4.qsa import DeviceQSACache

TILE = 32


def _upload(mesh, tensor, *, shard=None, dtype=ttnn.bfloat16, tiled=True):
    mapper = (
        ttnn.ReplicateTensorToMesh(mesh)
        if shard is None
        else ttnn.ShardTensorToMesh(mesh, dim=shard)
    )
    return ttnn.from_torch(
        tensor.contiguous(),
        device=mesh,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=mapper,
    )


@dataclass
class QSAStep:
    """Positions and RoPE rows shared by all resident QSA layers in one step."""

    start: int
    rows: int
    inputs: tuple | None = None

    def tensors(self, mesh, rope):
        """Upload only the consumed positions, once for the entire step."""
        if self.inputs is None:
            positions = torch.arange(
                self.start, self.start + self.rows, dtype=torch.int32
            )
            pos = _upload(mesh, positions, dtype=ttnn.int32, tiled=False)
            updates = (
                [
                    _upload(mesh, position, dtype=ttnn.int32, tiled=False)
                    for position in positions.split(1)
                ]
                if self.rows > 1
                else [pos]
            )
            cos, sin = (_upload(mesh, t[:, -self.rows :, None]) for t in rope)
            self.inputs = (pos, updates, cos, sin)
        return self.inputs


@dataclass
class QSAPages:
    """Per-request device state, with the committed length tracked separately."""

    key: ttnn.Tensor
    value: ttnn.Tensor
    index: ttnn.Tensor
    length: int


def _columns(tensor, first: int, width: int):
    return ttnn.slice(tensor, [0, 0, 0, first], [*tensor.shape[:3], first + width])


class DeviceQSA(ResidentBlock):
    """Run QSA and its MoE block without crossing the host boundary."""

    def __init__(self, loader, weights, index, config, layer, *, limit, bfp8):
        super().__init__(loader, weights, index, config, layer)
        self.dim = config.head_dim
        self.heads = config.num_attention_heads // loader.tp
        self.index_dim = config.indexer_head_dim
        self.eps = config.rms_norm_eps
        self.rotary = int(self.dim * config.partial_rotary_factor)
        if (
            config.num_key_value_heads != loader.tp
            or config.num_attention_heads % loader.tp
            or config.indexer_kv_heads != 1
            or config.attention_bias
            or self.rotary % (2 * TILE)
            or not 0 < self.heads <= TILE
        ):
            raise ValueError("Unsupported resident QSA head geometry")
        self.pages = -(-limit // TILE)
        prefix = f"model.language_model.layers.{index}.self_attn"

        def weight(name):
            return weights.tensor(f"{prefix}.{name}.weight")

        def packed():
            q, gate = (
                weight("q_proj")
                .reshape(config.num_attention_heads, 2, self.dim, config.hidden_size)
                .unbind(1)
            )
            shards = [t.flatten(0, 1).chunk(loader.tp) for t in (q, gate)]
            shards.extend(
                weight(name).chunk(loader.tp) for name in ("k_proj", "v_proj")
            )
            raw = weight("indexer.index_qk_proj")[-self.index_dim :]
            return torch.cat(
                [torch.cat((*chip, raw)) for chip in zip(*shards, strict=True)]
            ).T.contiguous()[None, None]

        self.qkvg = loader.put(f"{prefix}.device_qsa.packed", packed, ttnn.bfloat8_b, 3)
        self.proj_out = loader.put(
            f"{prefix}.device_qsa.out",
            lambda: weight("o_proj").T.contiguous()[None, None],
            ttnn.bfloat8_b,
            2,
        )
        self.q_norm, self.k_norm = (
            _upload(
                self.mesh,
                (1 + weight(name).float()).reshape(1, 1, 1, -1),
                dtype=ttnn.float32,
            )
            for name in ("q_norm", "k_norm")
        )
        self.cache_dtype = ttnn.bfloat8_b if bfp8 else ttnn.bfloat16
        self.page_table = _upload(
            self.mesh,
            torch.arange(self.pages, dtype=torch.int32)[None],
            dtype=ttnn.int32,
            tiled=False,
        )
        self.sdpa = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.mesh.compute_with_storage_grid_size(),
            q_chunk_size=TILE,
            k_chunk_size=0,
            exp_approx_mode=False,
            max_cores_per_head_batch=8,
        )
        self.kv_update, self.index_update = (
            ttnn.create_sharded_memory_config(
                (TILE, dim),
                ttnn.CoreGrid(y=1, x=1),
                ttnn.ShardStrategy.HEIGHT,
                ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            for dim in (self.dim, self.index_dim)
        )

    def upload_cache(self, keys, values, raw, length: int) -> QSAPages:
        """Page the existing host prefix in position order."""

        def page(t):
            rows = torch.nn.functional.pad(t[0], (0, 0, 0, self.pages * TILE - length))
            return rows.reshape(t.shape[1], self.pages, TILE, t.shape[-1]).transpose(
                0, 1
            )

        key, val = (
            _upload(self.mesh, page(t), shard=1, dtype=self.cache_dtype)
            for t in (keys, values)
        )
        index = _upload(self.mesh, page(raw[:, None]))
        return QSAPages(key, val, index, length)

    def download_tail(self, pages: QSAPages, start: int):
        """Recover device-written positions for the host sparse attention path."""

        def unpack(t, heads):
            packed = ttnn.to_torch(
                t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=1)
            )[:, :heads]
            rows = packed.transpose(0, 1).reshape(1, heads, -1, t.shape[-1])
            return rows[:, :, start : pages.length].contiguous()

        return (
            unpack(pages.key, 2),
            unpack(pages.value, 2),
            unpack(pages.index, 1)[:, 0],
        )

    def _heads(self, tensor, head_count, weight, cos, sin):
        rows = tensor.shape[2]
        heads = ttnn.reshape(tensor, (1, rows, head_count, self.dim))
        normed = ttnn.rms_norm(
            ttnn.typecast(heads, ttnn.float32),
            weight=weight,
            epsilon=self.eps,
            compute_kernel_config=HIFI3,
        )
        heads = ttnn.typecast(normed, ttnn.bfloat16)
        half = self.rotary // 2
        rotate = ttnn.concat(
            (ttnn.neg(_columns(heads, half, half)), _columns(heads, 0, half)), dim=3
        )
        rotary = _columns(heads, 0, self.rotary) * cos + rotate * sin
        return ttnn.concat(
            (rotary, _columns(heads, self.rotary, self.dim - self.rotary)), dim=3
        )

    def attention(self, hidden, pages: QSAPages, step: QSAStep, rope):
        """Append the pair and attend to each token's causal prefix."""
        rows = hidden.shape[2]
        if rows != step.rows or pages.length != step.start:
            raise ValueError("QSA decode positions disagree with the request's cache")
        pos, updates, cos, sin = step.tensors(self.mesh, rope)
        projected = ttnn.matmul(hidden, self.qkvg, compute_kernel_config=HIFI2)
        width = self.heads * self.dim
        q = self._heads(
            _columns(projected, 0, width), self.heads, self.q_norm, cos, sin
        )
        gate = _columns(projected, width, width)
        k = self._heads(
            _columns(projected, 2 * width, self.dim), 1, self.k_norm, cos, sin
        )
        v = ttnn.reshape(
            _columns(projected, 2 * width + self.dim, self.dim), (1, rows, 1, self.dim)
        )
        raw = ttnn.reshape(
            _columns(projected, 2 * (width + self.dim), self.index_dim),
            (1, rows, 1, self.index_dim),
        )
        for i, update in enumerate(updates):
            for cache, head, mem in (
                (pages.key, k, self.kv_update),
                (pages.value, v, self.kv_update),
                (pages.index, raw, self.index_update),
            ):
                value = (
                    head
                    if rows == 1
                    else ttnn.slice(head, [0, i, 0, 0], [1, i + 1, 1, head.shape[-1]])
                )
                ttnn.experimental.paged_update_cache(
                    cache,
                    ttnn.to_memory_config(value, mem),
                    update_idxs_tensor=update,
                    page_table=self.page_table,
                )
        q = ttnn.pad(q, [(0, 0), (0, 0), (0, TILE - self.heads), (0, 0)], 0)
        q = ttnn.reshape(q, (1, 1, rows * TILE, self.dim))
        output = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            pages.key,
            pages.value,
            page_table_tensor=self.page_table,
            cur_pos_tensor=pos,
            scale=self.dim**-0.5,
            program_config=self.sdpa,
            spec_multi_pos_tiles=rows if rows > 1 else 0,
        )
        output = ttnn.reshape(output, (1, rows, TILE, self.dim))
        output = ttnn.slice(output, [0, 0, 0, 0], [1, rows, self.heads, self.dim])
        gated = ttnn.reshape(output, (1, 1, rows, width)) * ttnn.sigmoid(gate)
        result = all_reduce(
            self.op.place,
            ttnn.matmul(gated, self.proj_out, compute_kernel_config=HIFI2),
        )
        pages.length += rows
        return result


class ResidentQSABlock(torch.nn.Module):
    """Use device QSA in decode and resume the host cache at the sparse boundary."""

    def __init__(self, host, accelerator: DeviceQSA, index: int, *, run_end: bool):
        super().__init__()
        self.host = host
        self.accelerator = accelerator
        self.index = index
        self.run_end = run_end

    def forward(
        self,
        x,
        *args,
        cache=None,
        device_decode=False,
        qsa_step=None,
        position_embeddings=None,
        **kwargs,
    ):
        del device_decode
        state = cache.layers[self.index] if cache is not None else None
        if isinstance(state, DeviceQSACache) and qsa_step is not None:
            device = self.accelerator
            if state.pages is None:
                state.pages = device.upload_cache(
                    state.keys, state.values, state.indexer_keys, state.get_seq_length()
                )
            activation = x if isinstance(x, ttnn.Tensor) else device.upload(x)
            mixed, injection = device.attn_mix.mix(activation)
            output = device.finish(
                device.attention(mixed, state.pages, qsa_step, position_embeddings),
                injection,
            )
            return device.download(output) if self.run_end else output
        if isinstance(state, DeviceQSACache) and state.pages is not None:
            state.restore_host(self.accelerator)
        return self.host(
            x, *args, cache=cache, position_embeddings=position_embeddings, **kwargs
        )
