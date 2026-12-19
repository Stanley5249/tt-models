"""Run requests on Inkling 2 Mini: prompts in passes, replies in steps that verify drafts.

A request keeps a lane. Its keys and values lie in blocks that the caller hands out (`KvPool`). The inputs of its
convolutions lie in the lane itself, and a prefix cache cannot share those. So the engine also keeps snapshots
of them at block boundaries. A new request may start at a boundary only if a snapshot of its prefix exists (`reusable`).

Every last token of a prompt goes through a step and not a pass, so all sampling happens in one place.
"""

import hashlib
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from tt_models.common.speculation import Proposal, Sampling, verify
from tt_models.models.inkling2.draft_reference import DRAFTS
from tt_models.models.inkling2.model import PASS_ROWS, Inkling2
from tt_models.models.inkling2.ops.attend import BLOCK
from tt_models.models.inkling2.ops.parts import TILE
from tt_models.models.inkling2.steps import (
    Decoder,
    DraftBlock,
    Job,
    Reader,
    Scores,
    capture,
)

# Rows of the recorded passes. A shorter part of a prompt leaves the last rows idle.
PASSES = (32, 64, 96, 128, 192, 256, 384, PASS_ROWS)
MARKS = 2  # snapshots that a lane keeps while it writes a reply
DRAFT_LANES = 4  # beyond this, every lane gets one row
REACH = 16  # a lane holds the inputs of its last 32 positions, which include the rows of the step

Tokens = np.ndarray[tuple[int], np.dtype[np.int32]]


def block_keys(tokens: Tokens, known: Sequence[bytes] = ()) -> list[bytes]:
    """A key for every whole block of a sequence, which stands for all tokens up to its end."""
    keys = list(known)
    data = np.ascontiguousarray(tokens, dtype=np.int32)
    for at in range(len(keys), len(tokens) // BLOCK):
        own = data[at * BLOCK : (at + 1) * BLOCK].tobytes()
        before = keys[-1] if keys else b""
        keys.append(hashlib.blake2b(before + own, digest_size=16).digest())
    return keys


class Snapshots:
    """Which prefix every snapshot on the device belongs to. The least recently used one makes room."""

    def __init__(self, count: int) -> None:
        """All of them are free."""
        self.free = list(range(count))
        self.slots: OrderedDict[bytes, int] = OrderedDict()

    def find(self, key: bytes) -> int | None:
        """The snapshot of a prefix."""
        if key in self.slots:
            self.slots.move_to_end(key)
        return self.slots.get(key)

    def take(self, key: bytes) -> int:
        """A snapshot to fill for a prefix."""
        slot = self.free.pop() if self.free else self.slots.popitem(last=False)[1]
        self.slots[key] = slot
        return slot

    def drop(self, key: bytes) -> None:
        """Forget a prefix."""
        if key in self.slots:
            self.free.append(self.slots.pop(key))


@dataclass
class Lane:
    """The sequence whose state a lane holds."""

    tokens: Tokens = field(default_factory=lambda: np.zeros(0, np.int32))
    keys: list[bytes] = field(default_factory=list)
    resume: int = -1  # the snapshot that the next pass or step starts from
    marks: deque[bytes] = field(default_factory=deque)  # of the reply, see `MARKS`
    net: torch.Tensor | None = None  # for the drafter, from the last token's row
    proposals: list[Proposal | None] = field(default_factory=list)

    @property
    def position(self) -> int:
        """The position of the next token."""
        return len(self.tokens)

    def extend(self, tokens: Tokens) -> None:
        """Add tokens that the model has read."""
        self.tokens = np.concatenate([self.tokens, tokens])
        self.keys = block_keys(self.tokens, self.keys)


@dataclass
class Row:
    """A lane's part of a step."""

    lane: int
    tokens: list[int]  # the rest of the prompt or the last token, and drafts
    drafts: int
    sampling: Sampling | None  # None: the caller samples from the logits


@dataclass
class Result:
    """What a step gives a lane: accepted drafts and one token more, or the logits of its rows."""

    tokens: list[int] = field(default_factory=list)
    logits: torch.Tensor | None = None


class Engine:
    """The lanes of a model, and the graphs that its passes and steps use."""

    def __init__(self, model: Inkling2) -> None:
        """Prepare passes, and a step for every number of running lanes. Needs the KV cache."""
        self.model = model
        self.lanes = [Lane() for _ in range(model.lanes)]
        self.snapshots = Snapshots(model.snapshots)
        shapes = [(1, 4), (1, 8), (2, 8), (4, 4), (8, 1), (16, 1)]
        if model.drafter is None:
            shapes = [(1, 8), (2, 1), (4, 1), (8, 1), (16, 1)]
        most = next(g for g, _ in shapes if g >= model.lanes)
        self.readers = [Reader(model, rows) for rows in PASSES]
        self.decoders = [Decoder(model, g, r) for g, r in shapes if g <= most]
        self.blocks = [
            DraftBlock(model, g)
            for g in sorted({g for g, _ in shapes})
            if model.drafter and g <= min(most, DRAFT_LANES)
        ]

    def warm_up(self) -> None:
        """Compile and record all graphs."""
        capture([*self.readers, *self.decoders, *self.blocks])
        # The inputs of a step are so small that waking other threads takes longer than the math.
        torch.set_num_threads(1)

    def close(self) -> None:
        """Free the traces."""
        for graph in (*self.readers, *self.decoders, *self.blocks):
            graph.release()

    # -- sequences ---------------------------------------------------------------

    def reusable(self, tokens: Tokens, limit: int) -> int:
        """The longest prefix of at most `limit` tokens that a request can start behind."""
        keys = block_keys(tokens[:limit])
        while keys and keys[-1] not in self.snapshots.slots:
            keys.pop()
        return len(keys) * BLOCK

    def start(self, lane: int, tokens: Tokens) -> None:
        """Make the lane hold these tokens, whose keys and values are in the cache."""
        own = self.lanes[lane]
        n = len(tokens)
        if own.position == n and np.array_equal(own.tokens, tokens):
            return
        new = self.lanes[lane] = Lane()
        if n:
            new.extend(tokens)
            slot = self.snapshots.find(new.keys[-1]) if n % BLOCK == 0 else None
            if slot is None:
                raise RuntimeError(f"no convolution state for a prefix of {n} tokens")
            new.resume = slot

    def width(self, count: int) -> int:
        """The rows that each of `count` lanes may have in a step."""
        groups = min(d.groups for d in self.decoders if d.groups >= count)
        return max(d.step_rows for d in self.decoders if d.groups == groups)

    def _decoder(self, rows: Sequence[Row]) -> Decoder:
        """The first of the smallest groups that holds the rows. Idle rows cost about 0.2 ms each."""
        most = max(len(row.tokens) for row in rows)
        return next(
            d for d in self.decoders if d.groups >= len(rows) and d.step_rows >= most
        )

    def read(self, lane: int, tokens: Tokens) -> None:
        """Add prompt tokens in as few passes as possible."""
        own = self.lanes[lane]
        assert self.model.pool is not None
        self.model.pool.flush()
        while len(tokens):
            start = own.position
            count = min(PASS_ROWS - start % TILE, len(tokens))
            ids = torch.from_numpy(tokens[:count].astype(np.int64))
            resume, own.resume = own.resume, -1
            own.extend(tokens[:count])
            boundary, save = own.position // BLOCK * BLOCK, -1
            if boundary > start and self.model.snapshots:
                key = own.keys[boundary // BLOCK - 1]
                if self.snapshots.find(key) is None:
                    save = self.snapshots.take(key)
            rows = start % TILE + count
            reader = next(r for r in self.readers if r.rows >= rows)
            reader.read(lane, ids, start, resume, save, boundary)
            tokens = tokens[count:]

    def _job(self, row: Row) -> Job:
        own = self.lanes[row.lane]
        start, save = own.position, -1
        boundary = start // BLOCK * BLOCK
        if boundary and start - boundary < REACH and self.model.snapshots:
            key = own.keys[boundary // BLOCK - 1]
            # A lane that resumes there has the snapshot already.
            if self.snapshots.find(key) is None:
                own.marks.append(key)
                if len(own.marks) > MARKS:
                    self.snapshots.drop(own.marks.popleft())
                save = self.snapshots.take(key)
        resume, own.resume = own.resume, -1
        return Job(row.tokens, start, resume, save, boundary)

    # -- steps -------------------------------------------------------------------

    def step(self, rows: Sequence[Row]) -> list[Result]:
        """Run one step. Lanes whose caller samples wait for `accept`."""
        decoder = self._decoder(rows)
        scores = decoder.step({row.lane: self._job(row) for row in rows})
        results = []
        for group, row in enumerate(rows):
            got = scores[row.lane]
            first = len(row.tokens) - row.drafts - 1  # the row of the last known token
            self.lanes[row.lane].net = got.net[first:] if got.net is not None else None
            self.lanes[row.lane].extend(np.array(row.tokens[: first + 1], np.int32))
            if row.sampling is None:
                logits = decoder.logits(group, len(row.tokens))[first:]
                results.append(Result(logits=logits))
                continue
            results.append(Result(self._verify(row, got, first)))
            self.accept(row.lane, results[-1].tokens)
        return results

    def _verify(self, row: Row, got: Scores, first: int) -> list[int]:
        assert row.sampling is not None
        own = self.lanes[row.lane]
        return verify(
            self.model.soft_cap(got.values[first:]),
            got.tokens[first:],
            row.tokens[first + 1 :],
            row.sampling,
            own.position,
            own.proposals[: row.drafts],
        )

    def accept(self, lane: int, tokens: list[int]) -> None:
        """Keep the drafts that a verified lane accepted. tokens: these, and the token after them."""
        own = self.lanes[lane]
        own.extend(np.array(tokens[:-1], np.int32))
        own.net = own.net[len(tokens) - 1] if own.net is not None else None

    def draft(
        self, anchors: dict[int, tuple[int, Sampling | None]]
    ) -> dict[int, list[int]]:
        """Propose what follows each lane's last token, which the model has not read yet."""
        most = len(self.blocks) and self.blocks[-1].groups
        room = {
            lane: self.model.max_tokens - self.lanes[lane].position for lane in anchors
        }
        if not anchors or len(anchors) > most or min(room.values()) <= DRAFTS + 1:
            return {lane: [] for lane in anchors}
        block = next(b for b in self.blocks if b.groups >= len(anchors))
        scores = block.draft(
            {lane: (t, self.lanes[lane].position) for lane, (t, _) in anchors.items()}
        )
        count = self.width(len(anchors)) - 1
        assert self.model.drafter is not None
        out = {}
        for lane, (token, sampling) in anchors.items():
            own, got = self.lanes[lane], scores[lane]
            assert own.net is not None
            assert got.net is not None
            assert got.hidden is not None
            out[lane], own.proposals = self.model.drafter.markov.draft(
                token,
                (got.net + own.net)[:count],
                got.values,
                got.tokens,
                got.hidden,
                sampling or Sampling(0.0, 0, 1.0, 0),
                own.position + 1,
            )
        return out
