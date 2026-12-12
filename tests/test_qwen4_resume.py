"""Prefix validation must survive vLLM slot reuse, preemption and speculative rejection."""

from array import array

import torch

from tt_models.models.qwen4.tenstorrent import _matches


def test_committed_prefix():
    row = torch.arange(163844, dtype=torch.int32)
    prefix = array("i", range(163840))
    n = len(prefix)
    assert _matches(prefix, row, n)
    assert _matches(array("i"), row, 0)
    assert not _matches(prefix, row, n - 1)
    assert not _matches(prefix, row[: n - 1], n)

    # Changing a draft is fine. Reusing a slot for a prompt with the same suffix isn't.
    row[n] = 1
    assert _matches(prefix, row, n)
    row[1] = 0
    assert not _matches(prefix, row, n)


def test_short_prompt_keeps_shape_through_partial_step():
    from unittest.mock import Mock

    from tt_models.models.qwen4.model import Lane, Qwen4TT
    from tt_models.models.qwen4.tenstorrent import Qwen4, Qwen4Config

    model = Mock(spec=Qwen4TT)
    model.lanes = [Lane([]) for _ in range(4)]
    model.widths.side_effect = lambda lane: [4] if lane else [1, 2, 4, 8]
    steps = []

    def run(entries, _depth, _host, *, min_lanes):
        steps.append((min_lanes, [len(e.tokens) for e in entries.values()]))
        for b, e in entries.items():
            model.lanes[b].tokens.extend(e.tokens)
        return {}

    model.run.side_effect = run
    serving = Qwen4(model, Qwen4Config(), 3, 1024)
    prompts = {b: (b, list(range(n)), n, True) for b, n in enumerate((9, 6))}
    serving._steps({}, prompts, 3)
    assert steps == [(4, [4, 4]), (4, [4, 2]), (4, [1])]
