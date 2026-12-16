"""The host part of the block drafter against its reference, on a tiny random model."""

from pathlib import Path
from unittest.mock import Mock

import torch

from tt_models.common.speculation import Sampling
from tt_models.models.inkling2.draft import SUCCESSORS, Markov
from tt_models.models.inkling2.draft_reference import Drafter

RANK, HIDDEN, VOCAB = 4, 16, SUCCESSORS
NEAR = 8  # tokens from the head's list


def tiny() -> Drafter:
    """A drafter without layers, whose vocabulary is small enough for `successors` to hold all of it."""
    torch.manual_seed(0)
    host = object.__new__(Drafter)
    host.layers, host.kv_heads, host.dim, host.rank, host.cap = 0, 1, 2, RANK, 30.0
    host.embed_weight, host.embed_norm = torch.randn(VOCAB, HIDDEN), torch.ones(HIDDEN)
    host.unembed = torch.randn(VOCAB, HIDDEN).bfloat16().float()
    host.mixes = torch.full([1, 4], 0.25)
    host.w = {
        "mask_embed": torch.randn(HIDDEN),
        "norm.weight": torch.ones(HIDDEN),
        "markov_head.dflare_norm.weight": torch.ones(HIDDEN),
        "markov_head.rnn_proj.weight": torch.randn(3 * RANK, 2 * RANK + 2 * HIDDEN),
        "markov_head.rnn_proj.bias": torch.randn(3 * RANK),
        "markov_head.markov_w1.weight": torch.randn(VOCAB, RANK),
    }
    host.correct = 8 * torch.randn(VOCAB, RANK), torch.randn(VOCAB)  # strong
    return host


def test_matches_reference(tmp_path: Path) -> None:
    """Tokens outside the head's list still win where the correction favors them."""
    host = tiny()
    ckpt = Mock()
    ckpt.get.return_value = host.unembed.bfloat16()
    markov = Markov(host, ckpt, tmp_path)
    weight = host.w["markov_head.rnn_proj.weight"][:, 2 * RANK :]
    outside = 0
    for anchor in range(0, VOCAB, 8):
        last = torch.randn(4, HIDDEN)
        want, _ = host.draft(anchor, 5, [], last)
        hidden = host.block(anchor, 5, [])[1:]
        before = host.mix(last[None], -1, "markov_head.dflare_norm.weight")
        fixed = torch.cat([hidden, before.expand_as(hidden)], -1) @ weight.T
        values, tokens = (hidden @ host.unembed.T).topk(NEAR)
        greedy = Sampling(0.0, 0, 1.0, 0)
        got, _ = markov.draft(anchor, fixed, values, tokens, hidden, greedy, 6)
        assert got == want[: len(got)]
        outside += sum(t not in near for t, near in zip(got, tokens, strict=False))
    assert outside
