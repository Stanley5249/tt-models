"""Sampled verification of MTP drafts from the target's largest logits.

The target head returns each row's MAX_TOP_K largest logits (`Head.candidates`). A request with
top-k up to that many samples from them exactly: temperature, then top-k, then top-p over the
top-k distribution, as vLLM's `apply_top_k_top_p_pytorch` does. The MTP drafts are the drafter's
argmax, a deterministic proposal, so a draft d is accepted with probability p(d), and a rejection
draws from p without d. The tokens are then distributed as sampling from the target alone
(Leviathan et al. 2023 with a one-hot proposal).

The random numbers come from the request's seed and the sampled token's position, like the
backend's host sampler, so a preempted request draws the same tokens again.
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

EPS = 1e-5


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


def verify(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    drafts: list[int],
    s: Sampling,
    first: int,
) -> list[int]:
    """The accepted drafts and one sampled token.

    logits, tokens: float32 [n, K] and int64 [n, K], the candidates of n rows, largest first;
    row i predicts the token at position `first` + i, and `drafts[i]` is the draft there.
    """
    out: list[int] = []
    for i in range(len(logits)):
        proposed = drafts[i] if i < len(drafts) else None
        if s.greedy:
            token = int(tokens[i, 0])
        else:
            probs = probabilities(logits[i], s)
            g = generator(s.seed, first + i)
            u = float(torch.rand(1, generator=g, dtype=torch.float64))
            j = -1
            if proposed is not None:
                hit = (tokens[i] == proposed).nonzero()
                j = int(hit[0, 0]) if len(hit) else -1
            if proposed is not None and j >= 0 and u < float(probs[j]):
                token = proposed
            else:
                if j >= 0:
                    probs[j] = 0
                # an exponential race: argmax(p / q) with q ~ Exp(1) draws from p
                q = torch.empty_like(probs).exponential_(generator=g)
                token = int(tokens[i, int((probs / q).argmax())])
        out.append(token)
        if token != proposed:
            break
    return out
