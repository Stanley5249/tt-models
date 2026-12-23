"""Which saved state a Qwen4 request continues, on the host with lanes that hold only tokens."""

from array import array
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import torch
from vllm_tenstorrent.model import Batch, PrefixBound

from tt_models.models.qwen4.lanes import Lane, Snapshot
from tt_models.models.qwen4.tenstorrent import (
    BLOCK_SIZE,
    PROMPT_ENDS,
    Qwen4,
    Qwen4Config,
    _matches,
    _Saved,
)


class FakeLanes:
    """`Lanes` without device states: it logs where each lane's state came from."""

    def __init__(self, count: int) -> None:
        self.lanes = [Lane(table=[]) for _ in range(count)]
        self.saved: list[object] = []
        self.log: list[tuple[str, int]] = []

    def __len__(self) -> int:
        return len(self.lanes)

    def __getitem__(self, lane: int) -> Lane:
        return self.lanes[lane]

    def reset(self, lane: int) -> None:
        self.log.append(("reset", lane))
        self.lanes[lane].tokens = array("i")

    def restore(self, snap: Snapshot, lane: int) -> None:
        self.log.append(("restore", lane))
        self.lanes[lane].tokens = snap.tokens[:]

    def move(self, src: int, dst: int) -> None:
        self.log.append(("move", dst))
        self.lanes[dst].tokens = self.lanes[src].tokens[:]

    def snapshot(self, slot: int | None, lane: int) -> Snapshot:
        return Snapshot(slot, self.lanes[lane].tokens[:], 0, 0, 0)

    def release(self, snap: Snapshot) -> None:
        pass


def qwen4(lanes: FakeLanes) -> Qwen4:
    model = cast("Any", SimpleNamespace(lanes=lanes, inputs=None))
    return Qwen4(model, Qwen4Config(), depth=3, max_model_len=65536)


def snapshot(tokens: range) -> Snapshot:
    return Snapshot(None, array("i", tokens), 0, 0, 0)


def test_committed_prefix() -> None:
    """The check survives vLLM slot reuse, preemption and speculative rejection."""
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


def test_a_prefix_hit_ends_at_a_saved_state() -> None:
    lanes = FakeLanes(2)
    model = qwen4(lanes)
    prompt = list(range(40000))
    assert isinstance(model, PrefixBound)  # so the scheduler asks
    assert model.reusable_prefix(prompt, 32704) == 0

    model.saved = [_Saved(snapshot(range(n)), end=False) for n in (1024, 16384)]
    assert model.reusable_prefix(prompt, 32704) == 16384
    assert model.reusable_prefix(prompt, 16384) == 16384
    assert model.reusable_prefix(prompt, 16320) == 1024
    assert model.reusable_prefix(prompt[1:], 32704) == 0

    model.marks[0] = snapshot(range(20032))
    assert model.reusable_prefix(prompt, 32704) == 20032

    # an unsampled chunk up to 24576 leaves its last token for the next one
    lanes[1].tokens = array("i", range(24575))
    assert model.reusable_prefix(prompt, 24576) == 24576


def test_a_lane_continues_the_longest_state() -> None:
    lanes = FakeLanes(3)
    model = qwen4(lanes)
    row = torch.arange(40000, dtype=torch.int32)
    model.saved = [_Saved(snapshot(range(n)), end=False) for n in (1024, 16384)]

    # Every prompt starts with the tokens of an empty lane, but the snapshot is longer.
    model._resume(1, row, 16384)
    assert lanes.log == [("restore", 1)]
    # a request with the same prompt in another lane
    lanes[1].tokens = array("i", range(17407))
    model._resume(2, row, 17408)
    # its own lane needs no copy, even if another one holds as much
    model._resume(2, row, 17408)
    assert lanes.log[1:] == [("move", 2)]
    model._resume(2, row + 1, 17408)
    assert lanes.log[2:] == [("reset", 2)]


def test_prompts_of_a_step_keep_each_others_states() -> None:
    """The first prompt saves the state it starts from, which drops the oldest prompt end: the one
    the second prompt continues."""
    lanes = FakeLanes(2)
    model = qwen4(lanes)
    ran: list[tuple[int, int]] = []

    def widths(lane: int) -> list[int]:
        del lane
        return [4]

    def prefill(tokens: list[int], stop: int, depth: int, lane: int) -> None:
        del depth
        ran.append((lane, stop - lanes[lane].position))
        lanes[lane].tokens = array("i", tokens[:stop])

    model.engine = cast("Any", SimpleNamespace(widths=widths, prefill=prefill))
    size, more = 8 * BLOCK_SIZE, 100
    model.marks[0] = snapshot(range(size))
    starts = [100_000 * (i + 1) for i in range(PROMPT_ENDS)]
    model.saved = [_Saved(snapshot(range(s, s + size)), end=True) for s in starts]
    batch = Batch(
        slots=np.array([0, 1], dtype=np.int32),
        starts=np.full(2, size, dtype=np.int32),
        ends=np.full(2, size + more, dtype=np.int32),
        tokens=[
            torch.arange(s, s + size + more, dtype=torch.int32) for s in (0, starts[0])
        ],
        pending=[None, None],
        page_tables=torch.zeros(1, 2, 16, dtype=torch.int32),
        sample=np.array([True, True]),
        host_logits=np.array([False, False]),
        device_sampling=None,
    )
    model._rows(batch, [[], []])
    assert lanes.log == [("restore", 0), ("restore", 1)]
    assert ran == [(0, more - 4), (1, more - 4)]
