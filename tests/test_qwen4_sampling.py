"""Qwen4's sampled MTP verification from the target's largest logits."""

import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from tt_models.models.qwen4.sampling import Sampling, draw, probabilities, verify


def _candidates(logits: torch.Tensor, k: int = 64):
    values, tokens = logits.topk(k, dim=-1)
    return values, tokens


def test_probabilities_match_vllm_top_k_top_p():
    torch.manual_seed(0)
    logits = torch.randn(1000) * 3
    values, tokens = _candidates(logits[None])
    s = Sampling(0.7, 20, 0.9, 0)
    got = torch.zeros(1000, dtype=torch.float64)
    got[tokens[0]] = probabilities(values[0], s)
    x = apply_top_k_top_p_pytorch(
        (logits / s.temperature)[None], torch.tensor([20]), torch.tensor([0.9])
    )
    want = x[0].double().softmax(-1)
    assert torch.allclose(got, want, atol=1e-6)


def test_verification_samples_the_target_distribution():
    # a draft that the target ranks second: the tokens must follow p, whatever the draft
    torch.manual_seed(1)
    logits = torch.randn(200)
    values, tokens = _candidates(logits[None])
    s = Sampling(1.0, 8, 1.0, 0)
    p = probabilities(values[0], s)
    draft = int(tokens[0, 1])
    counts = torch.zeros(64)
    n = 4000
    for seed in range(n):
        token = verify(values, tokens, [draft], Sampling(1.0, 8, 1.0, seed), 10)[0]
        counts[(tokens[0] == token).nonzero()[0, 0]] += 1
    freq = counts.double() / n
    assert (freq - p).abs().max() < 0.03
    assert counts[8:].sum() == 0  # nothing outside the top-k


def test_greedy_keeps_the_argmax_prefix():
    values = torch.tensor([[3.0, 1.0], [2.0, 1.0], [5.0, 0.0]])
    tokens = torch.tensor([[7, 8], [9, 4], [6, 5]])
    greedy = Sampling(0.0, 0, 1.0, 0)
    assert verify(values, tokens, [7, 9], greedy, 0) == [7, 9, 6]
    assert verify(values, tokens, [7, 4], greedy, 0) == [7, 9]
    assert verify(values, tokens, [8], greedy, 0) == [7]


def test_draws_depend_on_the_seed_and_position_only():
    torch.manual_seed(2)
    values, tokens = _candidates(torch.randn(1, 300))
    s = Sampling(1.0, 40, 0.95, 123)
    a = [verify(values, tokens, [], s, pos)[0] for pos in range(20)]
    b = [verify(values, tokens, [], s, pos)[0] for pos in range(20)]
    assert a == b
    assert len(set(a)) > 1


def test_sampled_drafts_keep_the_target_distribution():
    # the drafter's q differs from p and has tokens p lacks; the first token must follow p
    torch.manual_seed(3)
    target = torch.randn(300)
    drafter = target + torch.randn(300)
    values, tokens = _candidates(target[None])
    q_values, q_tokens = _candidates(drafter[None])
    p = probabilities(values[0], Sampling(1.0, 10, 1.0, 0))
    counts = torch.zeros(64)
    accepted = 0
    n = 4000
    for seed in range(n):
        s = Sampling(1.0, 10, 1.0, seed)
        x, q = draw(q_values[0], q_tokens[0], s, 11)
        token = verify(values, tokens, [x], s, 11, [q])[0]
        accepted += token == x
        counts[(tokens[0] == token).nonzero()[0, 0]] += 1
    assert (counts.double() / n - p).abs().max() < 0.03
    assert accepted > 0
