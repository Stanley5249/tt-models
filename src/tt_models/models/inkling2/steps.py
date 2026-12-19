"""The traced graphs of decode: a step of the target that verifies drafts, and a block of the drafter.

Both have a fixed number of groups of rows, and each run assigns a lane to every group.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, override

import torch
import ttnn

from tt_models.common.timeline import scope
from tt_models.models.inkling2.draft_reference import BLOCK, DRAFTS
from tt_models.models.inkling2.model import Inkling2, Inputs, Pass
from tt_models.models.inkling2.ops.attend import STEP_ROWS
from tt_models.models.inkling2.ops.parts import TILE, Span, parts_page, step_parts
from tt_models.models.inkling2.ops.rows import pack_rows, to_rows
from tt_models.models.inkling2.tensors import BF16, F32, RM

MAX_STEP = 16  # most rows of a decode step: `read` keeps its numbers in one tile face
HEAD_ROWS = 16  # most rows of a run of the head


class Job(NamedTuple):
    """What a lane does in a step: its next tokens from position `start` on."""

    tokens: list[int]
    start: int
    resume: int = -1  # see `Span`
    save: int = -1
    save_at: int = 0


@dataclass
class Scores:
    """What the head says about some rows: the largest logits [n, K] before the soft cap, and their tokens."""

    values: torch.Tensor
    tokens: torch.Tensor
    net: torch.Tensor | None  # [n, 3 R]: what the rows give the drafter's recurrent net
    hidden: torch.Tensor | None = None  # [n, H]: the head's input, of a block only


class _Graph:
    """Inputs on the device, and the trace that reads them."""

    def __init__(self, model: Inkling2, inputs: Inputs) -> None:
        self.model = model
        self.inputs = {name: model.put(*value) for name, value in inputs.items()}
        self.trace: int | None = None

    def build(self) -> None:
        """Run the graph and keep its outputs."""
        raise NotImplementedError

    def record(self) -> None:
        """Record the graph, see `capture`."""
        mesh = self.model.mesh
        self.trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        self.build()
        ttnn.end_trace_capture(mesh, self.trace, cq_id=0)

    def release(self) -> None:
        """Free the trace."""
        if self.trace is not None:
            ttnn.release_trace(self.model.mesh, self.trace)
            self.trace = None

    def run(self, inputs: Inputs) -> None:
        """Send the inputs, and start."""
        for name, value in inputs.items():
            host = self.model.put(*value, host=True)
            ttnn.copy_host_to_device_tensor(host, self.inputs[name])
        if self.trace is None:
            self.build()
        else:
            ttnn.execute_trace(self.model.mesh, self.trace, cq_id=0, blocking=False)

    def first_chip(self, x: ttnn.Tensor) -> torch.Tensor:
        """Read a tensor that both chips hold."""
        return ttnn.to_torch(ttnn.get_device_tensors(x)[0])


class Decoder(_Graph):
    """A step of the target for `groups` lanes with up to `step_rows` positions each."""

    def __init__(self, model: Inkling2, groups: int, step_rows: int) -> None:
        """Allocate the inputs."""
        self.groups, self.step_rows = groups, step_rows
        self.rows = groups * step_rows
        if self.rows > MAX_STEP or step_rows > STEP_ROWS:
            raise ValueError(f"{groups} groups of {step_rows} rows")
        self.model = model
        super().__init__(model, self._host([], []))
        i = self.inputs
        self.at = Pass(
            i["parts"],
            i["tau"],
            self.rows,
            (i["cos"], i["sin"]) if model.drafter else None,
            step_rows,
            i["positions"],
        )
        self.hidden: ttnn.Tensor | None = None
        self.lists: ttnn.Tensor | None = None
        self.net: ttnn.Tensor | None = None

    def _host(self, lanes: list[int], jobs: list[Job]) -> Inputs:
        ids = torch.zeros(TILE, dtype=torch.long)
        positions = torch.full([TILE], -1, dtype=torch.int32)
        spans = [Span(0, 0, 0, g * self.step_rows) for g in range(self.groups)]
        for g, (lane, job) in enumerate(zip(lanes, jobs, strict=True)):
            first, n = g * self.step_rows, len(job.tokens)
            spans[g] = Span(
                lane, job.start, n, first, job.resume, job.save, job.save_at
            )
            ids[first : first + n] = torch.tensor(job.tokens)
            positions[first : first + n] = torch.arange(job.start, job.start + n)
        tile, known = ttnn.TILE_LAYOUT, positions.clamp(min=0)
        out = {
            "x": (pack_rows(self.model.embed(ids[: self.rows])[0, 0]), BF16, RM),
            "tau": (self.model.tau(known).view(1, 1, 1, -1), F32, RM),
            "positions": (positions.view(1, 1, 1, -1), ttnn.int32, RM),
            "parts": (parts_page(step_parts(spans)), ttnn.uint32, RM),
        }
        if self.model.drafter:
            cos, sin = self.model.drafter.rope(known)
            out |= {"cos": (cos, BF16, tile), "sin": (sin, BF16, tile)}
        return out

    @override
    def build(self) -> None:
        """Run the graph and keep its outputs."""
        m = self.model
        x = ttnn.to_memory_config(self.inputs["x"], ttnn.L1_MEMORY_CONFIG)
        hidden, self.net = m.forward(x, self.at)
        with scope("head"):
            self.lists = m.head.top(hidden, m.head.weight)
            # for `logits`. A prefill pass needs all of L1.
            self.hidden = ttnn.to_memory_config(hidden, ttnn.DRAM_MEMORY_CONFIG)

    def step(self, jobs: dict[int, Job]) -> dict[int, Scores]:
        """Run the jobs of some lanes. Returns the scores of every row."""
        assert self.model.pool is not None
        self.model.pool.flush()
        self.run(self._host(list(jobs), list(jobs.values())))
        assert self.lists is not None
        values, tokens = self.model.head.candidates(self.lists, self.rows)
        net = None
        if self.net is not None:
            net = self.first_chip(self.net).float()[0, 0]
        out = {}
        for g, (lane, job) in enumerate(jobs.items()):
            at = slice(g * self.step_rows, g * self.step_rows + len(job.tokens))
            out[lane] = Scores(
                values[at], tokens[at], net[at] if net is not None else None
            )
        return out

    def logits(self, group: int, count: int) -> torch.Tensor:
        """All logits [count, V] of the first rows of a group in the last step."""
        assert self.hidden is not None
        return self.model.logits(self.hidden, group * self.step_rows, count)


class Reader(_Graph):
    """A pass of `rows` rows over a part of a prompt."""

    def __init__(self, model: Inkling2, rows: int) -> None:
        """Allocate the inputs."""
        self.rows = rows
        super().__init__(model, model.pass_inputs(rows, 0, torch.zeros(0).long()))

    @override
    def build(self) -> None:
        """Run the pass. All that it leaves is in the state of the lane."""
        self.model.run_pass(self.inputs).deallocate()

    def read(self, lane: int, ids: torch.Tensor, start: int, *state: int) -> None:
        """Read tokens as `Inkling2.prefill` does."""
        self.run(self.model.pass_inputs(self.rows, lane, ids, start, *state))


class DraftBlock(_Graph):
    """A run of the drafter for `groups` lanes."""

    def __init__(self, model: Inkling2, groups: int) -> None:
        """Allocate the inputs."""
        self.groups = groups
        if groups * BLOCK > TILE:
            raise ValueError(f"{groups} blocks in {TILE} rows")
        self.model = model
        super().__init__(model, self._host({}))
        self.lists: list[ttnn.Tensor] = []
        self.hidden: ttnn.Tensor | None = None
        self.net: ttnn.Tensor | None = None

    def _host(self, anchors: dict[int, tuple[int, int]]) -> Inputs:
        drafter = self.model.drafter
        assert drafter is not None
        x = drafter.mask.expand(TILE, -1).clone()
        positions = torch.zeros(TILE, dtype=torch.int32)
        spans = [Span(0, 0, 0, g * BLOCK) for g in range(self.groups)]
        for g, (lane, (token, start)) in enumerate(anchors.items()):
            first = g * BLOCK
            spans[g] = Span(lane, start, BLOCK, first)
            x[first] = self.model.embed(torch.tensor([token]))[0, 0, 0]
            positions[first : first + BLOCK] = torch.arange(start, start + BLOCK)
        cos, sin = drafter.rope(positions)
        tile = ttnn.TILE_LAYOUT
        return {
            "x": (x[None, None], BF16, tile),
            "cos": (cos, BF16, tile),
            "sin": (sin, BF16, tile),
            "parts": (parts_page(step_parts(spans)), ttnn.uint32, RM),
        }

    @override
    def build(self) -> None:
        """Run the graph and keep its outputs."""
        m, i = self.model, self.inputs
        assert m.drafter is not None
        assert m.pool is not None
        with scope("draft"):
            self.hidden, self.net = m.drafter.block(
                i["x"],
                m.pool.visits[len(m.visits) :],
                (i["cos"], i["sin"]),
                i["parts"],
                m.pool.tables,
                m.lanes,
            )
            rows = min(self.groups * BLOCK, HEAD_ROWS)
            self.lists = [
                m.head.top(
                    to_rows(m.place, self.hidden, rows, lower=lower), m.head.weight
                )
                for lower in (False, True)[: -(-self.groups * BLOCK // HEAD_ROWS)]
            ]

    def draft(self, anchors: dict[int, tuple[int, int]]) -> dict[int, Scores]:
        """anchors: the last known token of each lane, which the target has not read yet, and its position.

        Returns the scores of the drafts after each anchor.
        """
        self.run(self._host(anchors))
        assert self.net is not None
        rows = self.groups * BLOCK // len(self.lists)
        parts = [self.model.head.candidates(x, rows) for x in self.lists]
        values, tokens = (torch.cat(x) for x in zip(*parts, strict=True))
        net = self.first_chip(self.net).float()[0, 0]
        assert self.hidden is not None
        hidden = self.first_chip(self.hidden).float()[0, 0]
        return {
            lane: Scores(values[at], tokens[at], net[at], hidden[at])
            for g, lane in enumerate(anchors)
            for at in [slice(g * BLOCK + 1, g * BLOCK + 1 + DRAFTS)]
        }


def capture(graphs: Sequence[_Graph]) -> None:
    """Compile all graphs with idle lanes, then record them.

    A replay reuses the memory that its graph had free, so it can overwrite a program that was compiled later.
    """
    for graph in graphs:
        graph.build()
        if isinstance(graph, Decoder):
            graph.logits(0, 1)
    for graph in graphs:
        graph.record()
