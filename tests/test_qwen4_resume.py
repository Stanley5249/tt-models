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
