"""The Qwen4 MTP layer, which drafts the tokens that the next target step verifies."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import ttnn

from tt_models.common.device import HIFI3, TILE, WeightLoader
from tt_models.models.qwen4.layers import DecoderLayer, Ops, free
from tt_models.models.qwen4.ops.hyper import pick_rows
from tt_models.models.qwen4.ple_block import from_streams, to_streams

if TYPE_CHECKING:
    from collections.abc import Sequence

    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from tt_models.models.qwen4.attention import KVCache
    from tt_models.models.qwen4.checkpoint import Weights
    from tt_models.models.qwen4.steps import Prefill, Step


def streams_linear(x: ttnn.Tensor, w: ttnn.Tensor) -> ttnn.Tensor:
    """x [1, S, R, K] @ w [K, N] as one matmul of S * R rows: as a batch of S, ttnn's matmul reads w
    S times. R is a multiple of 32, so both reshapes keep the tiles."""
    _, S, R, K = x.shape
    y = ttnn.matmul(ttnn.reshape(x, [1, 1, S * R, K]), w, compute_kernel_config=HIFI3)
    return ttnn.reshape(y, [1, S, R, y.shape[3]])


class Drafter:
    """The MTP layer: from the target's residual streams at position p and the embedding of the
    token at p + 1, the block input of a decoder layer of its own, whose final mix the shared LM
    head turns into the draft of the token at p + 2.

        x_s = fc_hidden(norm_hidden(streams)_s) + fc_embedding(norm_embedding(embedding))
    """

    def __init__(
        self, loader: WeightLoader, weights: Weights, cfg: Qwen4ExpTextConfig, ops: Ops
    ):
        self.ops = ops
        self.mesh = loader.mesh
        self.rings: list[ttnn.Tensor] = []  # each lane's raw-key ring of the indexer
        self.streams, self.hidden = cfg.hc_count, cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        S, H = self.streams, self.hidden
        self.layer = DecoderLayer(
            loader, weights, cfg, "mtp.layers.0.", "MTP", False, False, ops
        )
        self.final_hyper = ops.upload_hyper(weights, "mtp.hyper_connection_mixer.")

        def get(name: str):
            return weights.tensor("mtp." + name)

        def linear(name: str):
            return loader.put(
                f"MTP.{name}", lambda: get(name + ".weight").T, ttnn.bfloat8_b
            )

        self.fc_hidden, self.fc_embedding = linear("fc_hidden"), linear("fc_embedding")

        def gamma(name: str, shape: Sequence[int]):
            return loader.put(
                f"MTP.{name}",
                lambda: (1.0 + get(name + ".weight").float()).reshape(shape),
            )

        self.g_hidden = gamma("pre_fc_norm_hidden", (1, S, 1, H))
        self.g_embedding = gamma("pre_fc_norm_embedding", (1, 1, 1, H))
        # The residual streams of each lane's last draft, lane b in row b: the input of the next.
        self.h = ttnn.from_torch(
            torch.zeros(1, S, TILE, H),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def forward(
        self,
        streams: ttnn.Tensor | None,
        step: Step,
        kv: KVCache | None,
        pick: bool,
    ):
        """streams: the target's residual `row_tiles` of the step's rows, or None to chain from the
        last drafts (`h`, one row per lane); step: the drafter's step of those rows, with the next
        tokens' embeddings. With `pick`, only the row `step.pick` selects of each lane goes on after
        the layer. Keeps the residual streams of those rows, one per lane, in `h`, and returns their
        final mix `row_tiles` for the LM head."""
        S, H = self.streams, self.hidden
        rows = step.lanes * step.rows
        hs = self.h if streams is None else to_streams(streams, S, H, rows)
        sq = ttnn.sum(ttnn.multiply(hs, hs), dim=-1, keepdim=True)
        inv = ttnn.rsqrt(
            ttnn.add(
                ttnn.multiply(ttnn.sum(sq, dim=1, keepdim=True), 1 / (S * H)), self.eps
            )
        )
        hn = ttnn.multiply(ttnn.multiply(hs, inv), self.g_hidden)
        branch = streams_linear(hn, self.fc_hidden)
        en = ttnn.multiply(
            ttnn.rms_norm(step.embed, epsilon=self.eps), self.g_embedding
        )
        emb = ttnn.matmul(en, self.fc_embedding, compute_kernel_config=HIFI3)
        x = from_streams(ttnn.add(branch, emb), S, H, rows)
        states = [[ring] for ring in self.rings[: step.lanes]]
        x, y, w = self.layer.decode(x, None, None, step, states, kv)
        if pick:
            picked = [
                pick_rows(self.ops.place, t, step.pick, step.lanes) for t in (x, y, w)
            ]
            free(x, y, w)
            x, y, w = picked
        mixed, out, _ = self.ops.hyper(x, self.final_hyper, y, w)
        free(x, y, w)
        hs = to_streams(out, S, H, step.lanes)
        out.deallocate(True)
        ttnn.copy(hs, self.h)
        hs.deallocate(True)
        return mixed

    def prefill(
        self,
        streams: ttnn.Tensor,
        embed: ttnn.Tensor,
        batch: Prefill,
        kv: KVCache,
        lane: int,
    ):
        """Write the KV cache of the rows of a prefill pass: streams, the target's residual
        [1, S, T, H] after the final mix, which it frees; embed [1, 1, T, H], the embeddings of
        the next tokens. The drafts of these rows are not needed, so the layer stops at its
        attention's K and V."""
        S, H = self.streams, self.hidden
        sq = ttnn.sum(ttnn.multiply(streams, streams), dim=-1, keepdim=True)
        inv = ttnn.rsqrt(
            ttnn.add(
                ttnn.multiply(ttnn.sum(sq, dim=1, keepdim=True), 1 / (S * H)), self.eps
            )
        )
        ttnn.multiply_(streams, inv)
        ttnn.multiply_(streams, self.g_hidden)
        hn = streams
        branch = streams_linear(hn, self.fc_hidden)
        hn.deallocate(True)
        en = ttnn.multiply(ttnn.rms_norm(embed, epsilon=self.eps), self.g_embedding)
        emb = ttnn.matmul(en, self.fc_embedding, compute_kernel_config=HIFI3)
        x = ttnn.add(branch, emb)
        free(branch, emb, en)
        layer = self.layer
        mixed, _, w = self.ops.hyper.prefill(x, layer.attn_hyper)
        free(x, w)
        assert layer.self_attn is not None
        layer.self_attn.fill(mixed, kv, batch.rows, self.rings[lane])
        mixed.deallocate(True)
