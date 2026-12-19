"""The block drafter of Inkling 2 Mini on an N300. `draft_reference.py` explains its architecture.

The drafter keeps keys and values of the target's positions. They come from features of the target, so every pass
of the target also runs `context` on its rows. `block` then drafts after the last known token of each lane: it writes
the keys and values of its own eight rows behind the context, where the next pass of the target overwrites them.

The recurrent net that corrects the drafts from left to right runs on the host (`Markov`). Scoring the whole
vocabulary there takes too long, so it looks at the tokens that the target's head ranks highest for the uncorrected
draft, and at the tokens that its correction favors after the draft before (`successors`).
"""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import ttnn

from tt_models.common.device import WeightLoader
from tt_models.common.ops.pair_reduce import pair_reduce
from tt_models.common.ops.placement import Placement
from tt_models.common.speculation import Proposal, Sampling, draw
from tt_models.models.inkling2 import draft_reference
from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.draft_reference import BLOCK
from tt_models.models.inkling2.ops.attend import (
    KV,
    MASKED,
    Cache,
    attend,
    distance_table,
    store,
)
from tt_models.models.inkling2.ops.parts import TILE
from tt_models.models.inkling2.tensors import (
    BF16,
    DRAM,
    Norm,
    linear,
    split_heads,
    weighted,
)

# Drafting stops where the chance that all drafts so far are right falls below this. Every row of a step reads the
# weights of more experts (about 1.8 ms), and such a draft rarely pays for that.
LEAST_CHANCE = 0.2
SUCCESSORS = 128  # per token, see `successors`

Angles = tuple[ttnn.Tensor, ttnn.Tensor]  # cosines and sines [1, 1, T, D]


def by_pairs(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Reorder the last axis so that the two values that a rotation mixes are neighbours in each head."""
    return x.unflatten(-1, (-1, 2, dim // 2)).transpose(-1, -2).flatten(-3)


class Rope:
    """Rotations by position, for heads whose values `by_pairs` ordered."""

    def __init__(self, dim: int, theta: float) -> None:
        """Set the speed of every pair."""
        half = dim // 2
        speed = theta ** (-torch.arange(half, dtype=torch.float64) / half)
        self.speed = speed.repeat_interleave(2)

    def __call__(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cosines and sines [1, 1, T, D] of T positions."""
        angle = (positions.double()[:, None] * self.speed)[None, None]
        return angle.cos().float(), angle.sin().float()


class Layer:
    """The weights of a layer."""

    def __init__(
        self, i: int, host: draft_reference.Drafter, load: WeightLoader
    ) -> None:
        """Upload the weights, or read them from the cache."""
        self.local = i in host.local
        dim = host.dim

        def put(
            name: str,
            build: Callable[[], torch.Tensor],
            dtype: ttnn.DataType = BF16,
            **kwargs: Any,
        ) -> ttnn.Tensor:
            return load.put(f"draft.L{i}.{name}", build, dtype, **kwargs)

        def get(name: str) -> torch.Tensor:
            return host.w[f"layers.{i}.{name}.weight"]

        def rotated(name: str) -> torch.Tensor:
            return by_pairs(get(name).T, dim).T

        def across(parts: list[torch.Tensor]) -> torch.Tensor:
            """Columns for `shard_dim` 3: every chip's share of each [N, K] part side by side."""
            shares = zip(*(part.T.chunk(load.tp, -1) for part in parts), strict=True)
            return torch.cat([x for share in shares for x in share], -1)[None, None]

        def columns(name: str, build: Callable[[], list[torch.Tensor]]) -> ttnn.Tensor:
            return put(name, lambda: across(build()), KV, shard_dim=3)

        def rows(name: str, weight: str) -> ttnn.Tensor:
            return put(name, lambda: get(weight).T[None, None], KV, shard_dim=2)

        a = "self_attn."
        self.w_context = columns(
            "w_context", lambda: [rotated(a + "k_proj_ctx"), get(a + "v_proj_ctx")]
        )
        self.w_qkv = columns(
            "w_qkv",
            lambda: [rotated(a + "q_proj"), rotated(a + "k_proj"), get(a + "v_proj")],
        )
        self.w_o = rows("w_o", a + "o_proj")
        self.gate = columns("gate", lambda: [get("mlp.gate_proj")])
        self.up = columns("up", lambda: [get("mlp.up_proj")])
        self.down = rows("down", "mlp.down_proj")

        self.q_norm, self.k_norm, self.k_norm_context = (
            Norm(put, s, lambda s=s: by_pairs(get(a + s), dim))
            for s in ("q_norm", "k_norm", "k_norm_ctx")
        )
        self.context_norm, self.attn_norm, self.mlp_norm = (
            Norm(put, s, lambda s=s: get(s))
            for s in ("dflare_norm", "input_layernorm", "post_attention_layernorm")
        )


class Drafter:
    """The device part of the drafter."""

    def __init__(self, place: Placement, ckpt: Checkpoint, load: WeightLoader) -> None:
        """Load the weights."""
        host = draft_reference.Drafter(ckpt)
        self.place = place
        tp = load.tp
        self.heads, self.kv_heads = host.heads // tp, host.kv_heads // tp
        self.dim, self.hidden = host.dim, ckpt.config.hidden_size
        self.rope = Rope(host.dim, host.theta)
        self.layers = [Layer(i, host, load) for i in range(host.layers)]
        self.norm = Norm(load.put, "draft.norm", lambda: host.w["norm.weight"])
        self.before_norm = Norm(
            load.put,
            "draft.before_norm",
            lambda: host.w["markov_head.dflare_norm.weight"],
        )
        mixes = host.mixes
        self.mixes = [
            load.put(f"draft.mix{i}", lambda row=row: row.view(1, -1, 1, 1))
            for i, row in enumerate(mixes)
        ]
        self.tables = [
            load.put(
                f"draft.table{i}",
                lambda local=layer.local: distance_table(
                    torch.zeros(16, 1), local=local, window=host.window + BLOCK
                )[None, None],
                KV,
            )
            for i, layer in enumerate(self.layers)
        ]
        turn = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
        self.turn = load.put(
            "draft.turn", lambda: torch.block_diag(*[turn] * (TILE // 2))[None, None]
        )
        rnn, past = host.w["markov_head.rnn_proj.weight"], 2 * host.rank
        self.to_rnn, self.before_to_rnn = (
            load.put(
                f"draft.{name}",
                lambda at=at: rnn[:, at : at + self.hidden].T[None, None],
                KV,
            )
            for name, at in (("to_rnn", past), ("before_to_rnn", past + self.hidden))
        )
        shape = [1, self.heads, TILE, TILE]
        self.no_bias = load.put("draft.no_bias", lambda: torch.zeros(shape))
        self.no_sink = load.put("draft.no_sink", lambda: torch.full(shape, MASKED))
        self.mask = host.w["mask_embed"]
        self.markov = Markov(host, ckpt, load.cache_dir)

    @property
    def locals(self) -> list[bool]:
        """Whether each layer reads a window only."""
        return [layer.local for layer in self.layers]

    def _rotate(self, x: ttnn.Tensor, angles: Angles) -> ttnn.Tensor:
        return ttnn.experimental.rotary_embedding_llama(
            x, *angles, self.turn, is_decode_mode=False, memory_config=DRAM
        )

    def _store(
        self,
        cache: Cache,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        parts: ttnn.Tensor,
        pages: ttnn.Tensor,
        lanes: int,
    ) -> None:
        store(cache, ttnn.typecast(k, KV), ttnn.typecast(v, KV), parts, pages, lanes)

    def context(
        self,
        features: list[ttnn.Tensor],
        caches: list[Cache],
        angles: Angles,
        parts: ttnn.Tensor,
        pages: ttnn.Tensor,
        lanes: int,
    ) -> ttnn.Tensor:
        """Store the keys and values of a pass of the target.

        Returns what each row gives the recurrent net if the drafts follow it: [1, 1, T, 3 R].
        """
        sources = ttnn.concat(features, 1, memory_config=DRAM)
        rows, kv, dim = sources.shape[2], self.kv_heads, self.dim
        for layer, mix, cache in zip(self.layers, self.mixes, caches, strict=False):
            x = layer.context_norm(weighted(sources, mix))
            both = split_heads(linear(x, layer.w_context), 2 * kv)
            k = ttnn.slice(both, [0, 0, 0, 0], [1, kv, rows, dim])
            v = ttnn.slice(both, [0, kv, 0, 0], [1, 2 * kv, rows, dim])
            k = self._rotate(layer.k_norm_context(k), angles)
            self._store(cache, k, v, parts, pages, lanes)
        before = self.before_norm(weighted(sources, self.mixes[-1]))
        return linear(before, self.before_to_rnn)

    def block(
        self,
        x: ttnn.Tensor,
        caches: list[Cache],
        angles: Angles,
        parts: ttnn.Tensor,
        pages: ttnn.Tensor,
        lanes: int,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Draft after each lane's anchor. x [1, 1, T, H]: the rows of `embed`, eight per lane.

        Returns the hidden states for the target's head, and what they give the recurrent net.
        """
        rows, dim, heads, kv = x.shape[2], self.dim, self.heads, self.kv_heads
        for layer, table, cache in zip(self.layers, self.tables, caches, strict=True):
            every = split_heads(linear(layer.attn_norm(x), layer.w_qkv), heads + 2 * kv)
            q, k, v = (
                ttnn.slice(every, [0, a, 0, 0], [1, b, rows, dim])
                for a, b in (
                    (0, heads),
                    (heads, heads + kv),
                    (heads + kv, heads + 2 * kv),
                )
            )
            self._store(
                cache,
                self._rotate(layer.k_norm(k), angles),
                v,
                parts,
                pages,
                lanes,
            )
            q = ttnn.multiply(self._rotate(layer.q_norm(q), angles), 1 / math.sqrt(dim))
            out = attend(
                q,
                self.no_bias,
                self.no_sink,
                cache,
                table,
                parts,
                pages,
                lanes,
                BLOCK,
                block=True,
            )
            out = ttnn.experimental.nlp_concat_heads(out, memory_config=DRAM)
            x = ttnn.add(x, pair_reduce(self.place, linear(out, layer.w_o)))
            h = layer.mlp_norm(x)
            h = ttnn.multiply(
                linear(h, layer.gate, activation="silu"), linear(h, layer.up)
            )
            x = ttnn.add(x, pair_reduce(self.place, linear(h, layer.down)))
        hidden = self.norm(x)
        return hidden, linear(hidden, self.to_rnn)


def successors(host: draft_reference.Drafter) -> torch.Tensor:
    """The tokens [V, SUCCESSORS] that the correction favors most after each token.

    The correction also depends on the block's output and on earlier drafts. An average of the output without any
    context stands in for both.
    """
    w, r, (by_token, offset) = host.w, host.rank, host.correct
    weight = w["markov_head.rnn_proj.weight"]
    empty = torch.zeros(0, host.kv_heads, host.dim)
    vocab, wide = len(by_token), len(w["norm.weight"])
    hidden = torch.cat(
        [
            host.block(token, 0, [(empty, empty)] * host.layers)[1:]
            for token in range(0, vocab, vocab // 32)
        ]
    ).mean(0)
    fixed = weight[:, 2 * r : 2 * r + wide] @ hidden + w["markov_head.rnn_proj.bias"]
    out = (
        fixed[2 * r :]
        + w["markov_head.markov_w1.weight"] @ weight[2 * r :, r : 2 * r].T
    )
    return torch.cat(
        [
            (part.tanh() @ by_token.T + offset).topk(SUCCESSORS).indices.int()
            for part in out[:vocab].split(1024)
        ]
    )


class Markov:
    """The recurrent net that makes each draft depend on the one before."""

    def __init__(
        self, host: draft_reference.Drafter, ckpt: Checkpoint, cache: Path
    ) -> None:
        """Keep what the host needs. The first start computes `successors`, which takes a minute."""
        weight, r = host.w["markov_head.rnn_proj.weight"], host.rank
        self.rank, self.cap = r, host.cap
        self.past = weight[:, : 2 * r].T.contiguous()
        self.bias = host.w["markov_head.rnn_proj.bias"]
        self.tokens = host.w["markov_head.markov_w1.weight"]
        self.by_token, self.offset = host.correct
        # Each draft reads rows of these two at random, and a page fault in a mapped file takes longer than the math.
        self.unembed = ckpt.get("unembed.weight").clone()
        path = cache / f"draft.successors{SUCCESSORS}.pt"
        if not path.exists():
            torch.save(successors(host), path)
        self.successors = torch.load(path)

    def draft(
        self,
        anchor: int,
        fixed: torch.Tensor,
        values: torch.Tensor,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        sampling: Sampling,
        first: int,
    ) -> tuple[list[int], list[Proposal | None]]:
        """Pick the tokens after the anchor, from left to right, until they are unlikely.

        fixed [D, 3 R]: the part of the net's input that does not depend on drafts, without the bias. values,
        tokens [D, K]: the head's largest logits for each draft. hidden [D, H]: the head's input. first: the
        position of the first draft.
        """
        state, token = torch.zeros(self.rank), anchor
        drafts: list[int] = []
        proposals: list[Proposal | None] = []
        fixed, chance = fixed + self.bias, 1.0
        for step in range(len(fixed)):
            x = torch.cat([state, self.tokens[token]]) @ self.past
            gate, new, out = (fixed[step] + x).chunk(3)
            gate = gate.sigmoid()
            state = gate * state + (1 - gate) * new.tanh()
            more = self.successors[token].long()
            near = torch.cat([tokens[step], more])
            base = torch.cat(
                [
                    values[step],
                    self.unembed.index_select(0, more).float() @ hidden[step],
                ]
            )
            bias = self.by_token.index_select(0, near) @ out.tanh()
            logits = base + bias + self.offset[near]
            logits = torch.tanh(logits / self.cap) * self.cap
            twice = (more[:, None] == tokens[step]).any(1)
            logits[len(tokens[step]) :][twice] = -math.inf
            chance *= float(logits.softmax(-1).max())
            if chance < LEAST_CHANCE:
                break
            if sampling.greedy:
                token = int(near[logits.argmax()])
                proposals.append(None)
            else:
                order = logits.argsort(descending=True)
                token, q = draw(logits[order], near[order], sampling, first + step)
                proposals.append(q)
            drafts.append(token)
        return drafts, proposals
