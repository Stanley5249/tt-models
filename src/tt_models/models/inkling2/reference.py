"""Inkling 2 Mini in plain fp32 PyTorch, one whole sequence at a time.

The device model is checked against this file, so it favors reading over speed: no caches, no
batches, and one name for each idea of the model.

**Attention residuals.** A sublayer does not read the sum of everything before it. The residual
stream is cut into blocks of six layers. Each sublayer has a learned query that scores every
finished block and the running one, and reads the softmax mix of their normalized values.

**The loop.** Layers 6 to 17 run three times with the same weights. Every pass starts from the
state after layer 5. From the second pass on, each sublayer also reads a message: a mix of the
two blocks that the previous pass produced. A small gated controller blends the message in.

**Short convolutions.** Keys, values and the outputs of both sublayers pass through a causal
convolution over the last four tokens.

**Relative attention.** No rotary embedding. Each head adds a bias that depends on the distance
to the key, up to 1024 tokens. A per-token sink can take attention away from all keys.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F  # noqa: N812 - the usual name

from tt_models.models.inkling2.checkpoint import Checkpoint
from tt_models.models.inkling2.config import Config, Visit

type Probe = Callable[[str, torch.Tensor], None]


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale the last dimension to a mean square of one."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def clip(x: torch.Tensor, threshold: float, eps: float = 1e-6) -> torch.Tensor:
    """Shrink vectors that are longer than the threshold."""
    return x * (threshold / (x.norm(dim=-1, keepdim=True) + eps)).clamp(max=1.0)


def mix(
    sources: list[torch.Tensor], queries: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Read the sources [T, H] with each query [Q, H]: [Q, T, H]."""
    values = torch.stack([rms(s, eps) for s in sources])
    weights = torch.einsum("qh,nth->qtn", queries, values).softmax(-1)
    return torch.einsum("qtn,nth->qth", weights, values)


def lagged(x: torch.Tensor, lag: int) -> torch.Tensor:
    """Row t holds x[t - lag], or zeros before the sequence."""
    return F.pad(x, (0, 0, lag, 0))[: x.shape[0]]


def convolve(x: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """Convolve [T, C] with static taps [C, W], the oldest token first."""
    width = taps.shape[1]
    total = x + sum(lagged(x, width - 1 - k) * taps[:, k] for k in range(width))
    return total * (width + 1) ** -0.5


def convolve_dynamic(
    x: torch.Tensor, taps: torch.Tensor, change: torch.Tensor
) -> torch.Tensor:
    """Convolve with taps [W, C], the newest token first, plus a change [T, heads, W] per token."""
    width, heads = taps.shape[0], change.shape[1]
    total = x
    for lag in range(width):
        per_head = change[:, :, lag].repeat_interleave(x.shape[1] // heads, 1)
        total = total + lagged(x, lag) * (taps[lag] + per_head)
    return total * (2 * width + 1) ** -0.5


@dataclass
class Stream:
    """The residual stream: finished blocks and the running one."""

    blocks: list[torch.Tensor] = field(default_factory=list)
    partial: torch.Tensor | None = None

    @property
    def sources(self) -> list[torch.Tensor]:
        """What an attention sublayer reads."""
        assert self.partial is not None
        return [*self.blocks, self.partial]

    def copy(self) -> "Stream":
        """Fork the stream. Tensors are never changed in place."""
        return Stream(list(self.blocks), self.partial)


class Reference:
    """Compute hidden states and logits of whole sequences, reading weights as they are needed."""

    def __init__(self, ckpt: Checkpoint, probe: Probe | None = None) -> None:
        """`probe` receives every named intermediate, such as `v12.attn_out`."""
        self.ckpt = ckpt
        self.cfg: Config = ckpt.config
        self.probe = probe or (lambda _name, _x: None)
        self.scale = self.cfg.hidden_size**-0.5
        self.message_queries = self._message_queries()

    def _get(self, name: str) -> torch.Tensor:
        return self.ckpt.get(name).float()

    def _message_queries(self) -> torch.Tensor:
        """[core layers, 4, H], for the streams attn, k, v and mlp."""
        hidden = self.cfg.hidden_size
        own = self._get("middle_cycle_cross_pass_queries").view(-1, 2, hidden)
        kv = self._get("middle_cycle_cross_pass_kv_queries").view(-1, 2, hidden)
        return torch.stack([own[:, 0], kv[:, 0], kv[:, 1], own[:, 1]], 1) * self.scale

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Normalized embeddings [T, H]."""
        return rms(self._get("embed.weight")[ids]) * self._get("embed_norm.weight")

    @torch.no_grad()
    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        """Run every visit over a sequence [T] and return the normalized output [T, H]."""
        cfg = self.cfg
        stream = Stream(partial=self.embed(ids))
        prelude, bank = stream, None
        for visit in cfg.visits:
            if visit.layer == cfg.core_start:
                if visit.loop == 0:
                    prelude = stream.copy()
                else:
                    # The blocks that the last pass added are this pass's messages.
                    bank = stream.sources[len(prelude.blocks) + 1 :]
                    stream = prelude.copy()
            if visit.layer == cfg.core_end:
                bank = None
            self._visit(visit, stream, bank)
        query = self._get("attn_res.output_query").view(1, -1) * self.scale
        return rms(mix(stream.sources, query)[0]) * self._get("norm.weight")

    @torch.no_grad()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Soft-capped logits of the real vocabulary."""
        cap = self.cfg.final_logit_softcapping
        out = hidden @ self._get("unembed.weight").T
        return (torch.tanh(out / cap) * cap)[..., : self.cfg.unpadded_vocab_size]

    def _visit(
        self, visit: Visit, stream: Stream, bank: list[torch.Tensor] | None
    ) -> None:
        cfg, i = self.cfg, visit.layer
        name, p = f"v{visit.number}", f"layers.{i}."
        assert stream.partial is not None
        messages = None
        if bank is not None:
            messages = mix(bank, self.message_queries[i - cfg.core_start], 0.0)

        # Attention. Its inputs are q, k and v; local layers read one mix for all three.
        if visit.number == 0:
            reads = stream.partial[None]
        else:
            queries = self._get(f"attn_res.attn_queries.{i - 1}").view(
                -1, cfg.hidden_size
            )
            reads = mix(stream.sources, queries * self.scale)
        reads = reads.expand(3, -1, -1)
        if messages is not None:
            reads = torch.stack(
                [
                    self._blend(i, s, reads[n], messages[n])
                    for n, s in enumerate(("attn", "k", "v"))
                ]
            )
        if cfg.is_local(i):
            norms = self._get(p + "attn_norm.weight").expand(3, -1)
        else:
            norms = torch.stack([self._get(f"{p}{s}_input_norm.weight") for s in "qkv"])
        out = self.attention(i, rms(reads) * norms[:, None], name)
        attended = convolve(out, self._get(p + "attn_sconv.weight").squeeze(1))
        self.probe(f"{name}.attn_out", attended)

        # Experts. The first layer of a block closes the block before it.
        if i % cfg.n_layers_per_attn_res_block == 0:
            stream.blocks.append(stream.partial)
            stream.partial = attended
        else:
            stream.partial = stream.partial + attended
        query = self._get(f"attn_res.mlp_queries.{i}").view(1, -1) * self.scale
        read = mix(stream.sources, query)[0]
        if messages is not None:
            read = self._blend(i, "mlp", read, messages[3])
        out = self.experts(i, rms(read) * self._get(p + "mlp_norm.weight"), name)
        stream.partial = stream.partial + convolve(
            out, self._get(p + "mlp_sconv.weight").squeeze(1)
        )
        self.probe(f"{name}.partial", stream.partial)

    def _blend(
        self, layer: int, stream: str, dest: torch.Tensor, message: torch.Tensor
    ) -> torch.Tensor:
        """Blend a loop message into a sublayer input."""
        p = f"layers.{layer}.controllers.{stream}."
        small = (
            torch.cat([rms(dest), rms(message)], -1) @ self._get(p + "down_weight").T
        )
        forget = torch.tanh(small @ self._get(p + "forget_weight").T)
        gain = torch.tanh(small @ self._get(p + "gain_weight").T)
        return (1 - forget) * dest + gain * message

    def attention(self, layer: int, x: torch.Tensor, name: str = "") -> torch.Tensor:
        """Attend over a whole sequence. x: the q, k and v inputs [3, T, H]."""
        cfg, p = self.cfg, f"layers.{layer}.attn."
        local = cfg.is_local(layer)
        tokens, heads, dim = x.shape[1], cfg.num_attention_heads, cfg.head_dim
        xq, xk, xv = x

        def project(source: torch.Tensor, weight: str) -> torch.Tensor:
            return source @ self._get(p + weight + ".weight").T

        q = project(xq, "wq_du").view(tokens, heads, dim) * self._get(
            p + "q_l2_clip.scale"
        )
        r = project(xq, "wr_du").view(tokens, heads, -1) * self._get(
            p + "rel_l2_clip.scale"
        )
        q = clip(q, cfg.qk_l2_clip_threshold)
        r = clip(r, cfg.rel_l2_clip_threshold)
        if not local:
            past = torch.arange(1, tokens + 1) / cfg.log_scaling_n_floor
            tau = 1 + cfg.log_scaling_alpha * past.clamp(min=1).log()
            q, r = q * tau[:, None, None], r * tau[:, None, None]
        keys = []
        for stream, source in (("k", xk), ("v", xv)):
            flat = project(source, f"w{stream}_dv")
            conv = p + stream + "_sconv."
            if local:
                flat = convolve(flat, self._get(conv + "weight").squeeze(1))
            else:
                change = source @ self._get(conv + "weight_proj").T
                change = change.view(tokens, cfg.num_key_value_heads, -1)
                flat = convolve_dynamic(flat, self._get(conv + "static_w"), change)
            keys.append(flat.view(tokens, cfg.num_key_value_heads, dim))
        k, v = clip(keys[0], cfg.qk_l2_clip_threshold), rms(keys[1])
        shared = heads // cfg.num_key_value_heads
        k, v = (t.repeat_interleave(shared, 1) for t in (k, v))

        # bias[h, t, j] = the head's bias for the distance t - j
        bias = torch.einsum("thd,de->hte", r, self._get(p + "rel_logits_proj.proj"))
        distance = torch.arange(tokens)[:, None] - torch.arange(tokens)
        near = (distance >= 0) & (distance < cfg.rel_extent)
        index = distance.clamp(0, cfg.rel_extent - 1).expand(heads, -1, -1)
        scores = torch.einsum("thd,jhd->htj", q, k) / math.sqrt(dim)
        scores = scores + bias.gather(2, index).masked_fill(~near, 0)
        allowed = near if local else distance >= 0
        scores = scores.masked_fill(~allowed, -math.inf)
        out = torch.einsum("htj,jhd->thd", scores.softmax(-1), v)
        kept = torch.sigmoid(scores.logsumexp(-1).T - project(xq, "attn_sink_proj"))
        gate = torch.sigmoid(project(xq, "gate_attn"))
        self.probe(f"{name}.kept", kept)
        return project((out * kept[..., None]).flatten(1) * gate, "wo_ud")

    def route(self, layer: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The weights and the ids [T, 8] of each token's experts."""
        p = f"layers.{layer}.mlp.gate."
        logits = x @ self._get(p + "weight").T
        chosen = logits.sigmoid() + self._get(p + "bias")
        ids = chosen.topk(self.cfg.num_experts_per_tok, -1).indices
        weights = F.logsigmoid(logits.gather(1, ids)).softmax(-1)
        return weights * self.cfg.route_scale, ids

    def experts(self, layer: int, x: torch.Tensor, name: str = "") -> torch.Tensor:
        """Sum each token's experts. x: [T, H]."""
        cfg = self.cfg
        weights, ids = self.route(layer, x)
        self.probe(f"{name}.experts", ids)
        out = torch.zeros_like(x)
        for expert in ids.unique().tolist():
            rows, slots = (ids == expert).nonzero(as_tuple=True)
            one = slice(expert, expert + 1)
            hidden = x[rows] @ self.ckpt.experts(layer, "w13", one)[0].T
            gate, up = hidden[:, 0::2], hidden[:, 1::2]
            gate = (
                cfg.mlp_gate_softcap
                * torch.tanh(gate / cfg.mlp_gate_softcap)
                * gate.sigmoid()
            )
            up = cfg.mlp_up_softcap * torch.tanh(up / cfg.mlp_up_softcap)
            product = gate * up * weights[rows, slots][:, None]
            out.index_add_(0, rows, product @ self.ckpt.experts(layer, "w2", one)[0].T)
        return out
