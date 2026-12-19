"""The block drafter of Inkling 2 Mini in plain fp32 PyTorch.

`mtp.safetensors` holds a dense transformer of three layers. One run proposes the seven tokens that
follow the last known token, the anchor. Its input is a block of eight positions: the anchor's embedding
and seven times a learned mask. The block attends to itself in both directions and to everything before
it. The keys and values of what came before do not come from the drafter's own layers. They are
projections of four features of the target model: the residual stream at the start of three visits,
and the normalized output.

The seven positions get logits from the target's head. A small recurrent net then corrects them from left
to right, because the block alone cannot make a token depend on the draft before it.
"""

import json
import math
import struct

import torch
from torch.nn import functional as F  # noqa: N812 - the usual name

from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.reference import rms

BLOCK = 8  # the anchor and seven masks
DRAFTS = BLOCK - 1


def rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotate [T, heads, D] by position, in two halves."""
    half = x.shape[-1] // 2
    speed = theta ** (-torch.arange(half) / half)
    angle = positions[:, None, None] * speed
    a, b = x[..., :half], x[..., half:]
    return torch.cat(
        [a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()], -1
    )


class Drafter:
    """Draft after any position of a sequence whose target features are known."""

    def __init__(self, ckpt: Checkpoint) -> None:
        """Read the weights, and share the embedding and the head of the target."""
        raw = json.loads((ckpt.root / "config.json").read_bytes())["mtp_config"]
        self.layers: int = raw["num_hidden_layers"]
        self.heads, self.kv_heads = (
            raw["num_attention_heads"],
            raw["num_key_value_heads"],
        )
        self.dim, self.theta = raw["head_dim"], raw["rope_theta"]
        self.local: list[int] = raw["local_layer_ids"]
        self.window: int = raw["sliding_window_size"]
        self.rank: int = raw["markov_rank"]
        self.features: list[int] = raw["target_layer_ids"]
        self.cap: float = ckpt.config.final_logit_softcapping
        path = ckpt.root / "mtp.safetensors"
        with path.open("rb") as file:
            (length,) = struct.unpack("<Q", file.read(8))
            names = [k for k in json.loads(file.read(length)) if k != "__metadata__"]
        ckpt.weight_map |= dict.fromkeys(names, path.name)
        self.w = {name: ckpt.read(name).float() for name in names}
        self.embed_weight = ckpt.get("embed.weight")
        self.embed_norm = ckpt.get("embed_norm.weight").float()
        self.unembed = ckpt.get("unembed.weight").float()[
            : ckpt.config.unpadded_vocab_size
        ]
        self.mixes = self.w["fuse_weight"].softmax(-1)
        out = self.w["markov_head.hidden_out.weight"]
        self.correct = (
            self.unembed @ out,
            self.unembed @ self.w["markov_head.hidden_out.bias"],
        )

    def mix(self, features: torch.Tensor, row: int, norm: str) -> torch.Tensor:
        """Weigh the features [T, 4, H] and normalize: [T, H]."""
        return rms(torch.einsum("f,tfh->th", self.mixes[row], features)) * self.w[norm]

    def context(
        self, features: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The keys and values [T, kv heads, D] of every layer for known positions 0 to T - 1."""
        out = []
        positions = torch.arange(features.shape[0])
        for i in range(self.layers):
            p = f"layers.{i}."
            x = self.mix(features, i, p + "dflare_norm.weight")
            k, v = (
                (x @ self.w[f"{p}self_attn.{s}_proj_ctx.weight"].T).unflatten(
                    -1, (self.kv_heads, -1)
                )
                for s in "kv"
            )
            k = rms(k) * self.w[p + "self_attn.k_norm_ctx.weight"]
            out.append((rope(k, positions, self.theta), v))
        return out

    def block(
        self, anchor: int, start: int, context: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> torch.Tensor:
        """Run the block at positions start to start + 7, whose context is [0, start). [8, H]."""
        x = self.w["mask_embed"].expand(BLOCK, -1).clone()
        x[0] = rms(self.embed_weight[anchor].float()) * self.embed_norm
        positions = torch.arange(start, start + BLOCK)
        for i, (ck, cv) in enumerate(context):
            p = f"layers.{i}."
            h = rms(x) * self.w[p + "input_layernorm.weight"]
            q, k, v = (
                (h @ self.w[f"{p}self_attn.{s}_proj.weight"].T).unflatten(-1, (n, -1))
                for s, n in (
                    ("q", self.heads),
                    ("k", self.kv_heads),
                    ("v", self.kv_heads),
                )
            )
            q, k = (
                rope(
                    rms(t) * self.w[f"{p}self_attn.{s}_norm.weight"],
                    positions,
                    self.theta,
                )
                for s, t in (("q", q), ("k", k))
            )
            first = max(start - self.window, 0) if i in self.local else 0
            k, v = torch.cat([ck[first:start], k]), torch.cat([cv[first:start], v])
            shared = self.heads // self.kv_heads
            k, v = (t.repeat_interleave(shared, 1) for t in (k, v))
            scores = torch.einsum("thd,jhd->htj", q, k) / math.sqrt(self.dim)
            out = torch.einsum("htj,jhd->thd", scores.softmax(-1), v).flatten(1)
            x = x + out @ self.w[p + "self_attn.o_proj.weight"].T
            h = rms(x) * self.w[p + "post_attention_layernorm.weight"]
            gate, up = (h @ self.w[f"{p}mlp.{s}_proj.weight"].T for s in ("gate", "up"))
            x = x + (F.silu(gate) * up) @ self.w[p + "mlp.down_proj.weight"].T
        return rms(x) * self.w["norm.weight"]

    @torch.no_grad()
    def draft(
        self,
        anchor: int,
        start: int,
        context: list[tuple[torch.Tensor, torch.Tensor]],
        last: torch.Tensor,
    ) -> tuple[list[int], list[float]]:
        """The seven most likely next tokens after the anchor at `start`, and their probabilities.

        last: the target features [4, H] of position start - 1.
        """
        hidden = self.block(anchor, start, context)[1:]
        base = hidden @ self.unembed.T
        before = self.mix(last[None], -1, "markov_head.dflare_norm.weight")
        inputs = torch.cat([hidden, before.expand_as(hidden)], -1)
        weight, r = self.w["markov_head.rnn_proj.weight"], self.rank
        fixed = inputs @ weight[:, 2 * r :].T + self.w["markov_head.rnn_proj.bias"]
        state, token = torch.zeros(r), anchor
        tokens: list[int] = []
        chances: list[float] = []
        for step in range(DRAFTS):
            x = torch.cat([state, self.w["markov_head.markov_w1.weight"][token]])
            gate, new, out = (fixed[step] + x @ weight[:, : 2 * r].T).chunk(3)
            state = gate.sigmoid() * state + (1 - gate.sigmoid()) * new.tanh()
            logits = base[step] + self.correct[0] @ out.tanh() + self.correct[1]
            logits = torch.tanh(logits / self.cap) * self.cap
            token = int(logits.argmax())
            tokens.append(token)
            chances.append(float(logits.softmax(-1)[token]))
        return tokens, chances
