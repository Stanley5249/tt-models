"""Sampled verification of MTP drafts from the target's largest logits.

The target and draft heads return each row's MAX_TOP_K largest logits (`Head.candidates`). A
request with top-k up to that many samples from them exactly: temperature, then top-k, then top-p
over the top-k distribution, as vLLM's `apply_top_k_top_p_pytorch` does. A sampled request draws
each draft x from the drafter's distribution q, the target accepts it with probability
min(1, p(x) / q(x)), and a rejection draws from the residual max(0, p - q), normalized. The tokens
are then distributed as sampling from the target alone (Leviathan et al. 2023). A draft without
its q, such as a greedy request's argmax, is a one-hot proposal: accepted with probability p(x),
and a rejection draws from p without x.

The random numbers come from the request's seed and the sampled token's position, like the
backend's host sampler, so a preempted request draws the same tokens again.
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

EPS = 1e-5
DRAFT_SALT = 0x5EED_D4AF  # separates the drafter's draws from the target's


@dataclass(frozen=True)
class Sampling:
    """A request's sampling parameters; temperature 0 is greedy."""

    temperature: float
    top_k: int
    top_p: float
    seed: int

    @property
    def greedy(self) -> bool:
        return self.temperature < EPS


def generator(seed: int, position: int) -> torch.Generator:
    """The random state of one draw, from the seed and the token's position (the backend's
    `vllm_tenstorrent.sampler.generator`)."""
    data = np.array([seed, position], dtype=np.int64).tobytes()
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest, "little") >> 1)


def probabilities(logits: torch.Tensor, s: Sampling) -> torch.Tensor:
    """The sampling distribution over a row's candidates, largest logit first: float64 [K]."""
    k = len(logits) if s.top_k <= 0 else min(s.top_k, len(logits))
    x = logits[:k].double() / s.temperature
    probs = x.softmax(-1)
    if s.top_p < 1:
        # vLLM: drop the smallest tokens whose ascending cumulative sum stays within 1 - top_p,
        # but never the largest one
        ascending = probs.flip(0)
        drop = ascending.cumsum(0) <= 1 - s.top_p
        drop[-1] = False
        probs = probs * ~drop.flip(0)
        probs = probs / probs.sum()
    return torch.cat([probs, probs.new_zeros(len(logits) - k)])


Proposal = tuple[
    torch.Tensor, torch.Tensor
]  # a draft's q: candidate tokens and probabilities


def _race(probs: torch.Tensor, g: torch.Generator) -> int:
    """An index drawn from unnormalized probabilities: argmax(p / e) with e ~ Exp(1)."""
    e = torch.empty_like(probs).exponential_(generator=g)
    return int((probs / e).argmax())


def draw(
    logits: torch.Tensor, tokens: torch.Tensor, s: Sampling, position: int
) -> tuple[int, Proposal]:
    """A draft drawn from the drafter's candidates (largest first) for the token at `position`:
    the token and its proposal q over the candidates."""
    q = probabilities(logits, s)
    token = int(tokens[_race(q, generator(s.seed ^ DRAFT_SALT, position))])
    return token, (tokens, q)


def _check(
    p: torch.Tensor, tokens: torch.Tensor, x: int, q: Proposal | None, u: float
) -> torch.Tensor | None:
    """None if the target accepts draft x, else the distribution to draw from, over `tokens`."""
    hit = (tokens == x).nonzero()
    j = int(hit[0, 0]) if len(hit) else -1
    px = float(p[j]) if j >= 0 else 0.0
    if q is None:
        if u < px:
            return None
        rest = p.clone()
        if j >= 0:
            rest[j] = 0
        return rest
    q_tokens, q_probs = q
    found = (q_tokens == x).nonzero()
    qx = float(q_probs[found[0, 0]]) if len(found) else 0.0
    if u * qx < px:
        return None
    # the residual max(0, p - q) on the target's candidates; q's other tokens have p = 0
    q_of = torch.zeros_like(p)
    match = tokens[:, None] == q_tokens[None, :]
    rows, cols = match.nonzero(as_tuple=True)
    q_of[rows] = q_probs[cols].to(q_of.dtype)
    rest = (p - q_of).clamp(min=0)
    return rest if float(rest.sum()) > 0 else p


def verify(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    drafts: list[int],
    s: Sampling,
    first: int,
    proposals: list[Proposal | None] | None = None,
) -> list[int]:
    """The accepted drafts and one sampled token.

    logits, tokens: float32 [n, K] and int64 [n, K], the candidates of n rows, largest first;
    row i predicts the token at position `first` + i, and `drafts[i]` is the draft there, drawn
    from `proposals[i]` (see `draw`) or, if that is None, a one-hot proposal.
    """
    out: list[int] = []
    for i in range(len(logits)):
        proposed = drafts[i] if i < len(drafts) else None
        if s.greedy:
            token = int(tokens[i, 0])
        else:
            p = probabilities(logits[i], s)
            g = generator(s.seed, first + i)
            u = float(torch.rand(1, generator=g, dtype=torch.float64))
            q = proposals[i] if proposals and i < len(proposals) else None
            rest = p if proposed is None else _check(p, tokens[i], proposed, q, u)
            if rest is None:
                assert proposed is not None
                token = proposed
            else:
                token = int(tokens[i, _race(rest, g)])
        out.append(token)
        if token != proposed:
            break
    return out
