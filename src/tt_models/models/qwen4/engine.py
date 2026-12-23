"""Qwen4 generation: runs the target steps, verifies the drafts and makes the next ones."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from tt_models.common import speculation as sampling
from tt_models.common.speculation import Sampling
from tt_models.models.qwen4.attention import DENSE_TOKENS
from tt_models.models.qwen4.ple_block import PARKED
from tt_models.models.qwen4.steps import PREFILL_ROWS

if TYPE_CHECKING:
    import ttnn

    from tt_models.models.qwen4.model import Qwen4TT

GREEDY = Sampling(0.0, 0, 1.0, 0)
PREFILL_MIN = 56  # rows below which decode steps of 8 rows beat a prefill pass


@dataclass
class Entry:
    """A lane's rows in a step: its tokens from its position on."""

    tokens: list[int]
    verify: bool = False  # the rows after the first are drafts to check
    next_token: int | None = None  # the known token after the rows, if any
    sampling: Sampling | None = (
        None  # how to pick the tokens after the rows; None is greedy
    )


class Engine:
    """Runs the lanes of a model whose graphs `Qwen4TT.prepare` captured."""

    def __init__(self, model: Qwen4TT):
        self.model = model
        self.lanes = model.lanes
        self.inputs = model.inputs
        self.sparse = False  # the graphs of the last `run`, see `Qwen4TT.variants`
        # the logits buffer of the last step and its lanes' rows
        self.pending: (
            tuple[ttnn.Tensor | torch.Tensor, int, dict[int, tuple[int, int]]] | None
        ) = None
        # the lanes of the last step that wait for `finish`: (their entries, config, positions)
        self.held: tuple[dict[int, Entry], tuple[int, int], dict[int, int]] | None = (
            None
        )
        self.host_rows: dict[int, torch.Tensor] = {}  # their logits rows

    def config(self, lanes: int, rows: int) -> tuple[int, int]:
        """The smallest step of `prepare` with lanes 0 .. lanes - 1 and `rows` rows each."""
        return min(
            (c for c in self.model.steps if c[0] >= lanes and c[1] >= rows),
            key=lambda c: (c[0] * c[1], c[1]),
        )

    def widths(self, lane: int) -> list[int]:
        """The rows per lane of the steps that run `lane`."""
        lanes = min(c[0] for c in self.model.steps if c[0] > lane)
        return sorted(c[1] for c in self.model.steps if c[0] == lanes)

    def logits(self, lane: int = 0) -> torch.Tensor:
        """The logits of a lane's rows of the last `run`, with `write_logits`."""
        assert self.pending is not None
        buffer, n, spans = self.pending
        if not isinstance(buffer, torch.Tensor):  # read every lane's rows once
            buffer = self.model.host_logits(buffer, n)
            self.pending = (buffer, n, spans)
        first, rows = spans[lane]
        return buffer[first : first + rows]

    def run(
        self,
        entries: dict[int, Entry],
        depth: int = 0,
        host: frozenset[int] = frozenset(),
    ) -> dict[int, tuple[list[int], list[int]]]:
        """Run one target step of the lanes of `entries`, and commit each lane's rows up to its
        first wrong draft when it verifies drafts.

        Returns per lane (the target's next token after each kept row, the drafts of the tokens
        after them), or nothing with `write_logits` (see `logits`). With `depth`, the drafter reads
        the kept rows and the token after each: the next row, then `next_token` or the target's own
        token, and lanes without `next_token` chain drafts up to `depth`.

        When every lane knows its `next_token`, the step returns nothing and reads nothing back:
        the host goes on to the next step while the device runs this one."""
        lanes = 1 + max(entries)
        config = self.config(lanes, max(len(e.tokens) for e in entries.values()))
        L, T = config
        step = self.model.steps[config]
        spans = {b: (self.lanes[b].position, len(e.tokens)) for b, e in entries.items()}
        rows: list[int] = []
        for b in range(L):
            e = entries.get(b)
            tokens = e.tokens if e is not None else [0]
            rows += tokens + tokens[-1:] * (T - len(tokens))  # inactive rows
        self.inputs.load_positions(step, spans)
        self.inputs.load_state(step, set(entries))
        self.inputs.load_tokens(step, rows)
        # the graphs that select tokens, if a row or a draft after it attends beyond DENSE_TOKENS
        last = max(self.lanes[b].position + len(e.tokens) for b, e in entries.items())
        self.sparse = last + depth >= DENSE_TOKENS and len(self.model.variants()) > 1

        def ple():  # while the layers before the PLE layer run
            parts = []
            for b in range(L):
                e = entries.get(b)
                lane_rows = rows[b * T : (b + 1) * T]
                parts.append(
                    self.inputs.ple_rows(lane_rows, lane=b)
                    if e is not None
                    else torch.zeros(T, self.model.cfg.ple_embed_dim or 0)
                )
            self.inputs.load_ple(step, torch.cat(parts))

        _, out, final = self.model.launch_target(config, ple, self.sparse)
        for b in range(L):
            if b not in entries:  # see `keep_matrix`
                self.lanes[b].ple_where = PARKED
        if self.model.write_logits:
            for b, e in entries.items():
                self.lanes[b].accept(e.tokens, len(e.tokens), T)
            self.pending = (
                out,
                L * T,
                {b: (b * T, len(e.tokens)) for b, e in entries.items()},
            )
            return {}
        firsts = {b: self.lanes[b].position for b in entries}
        held = {b: e for b, e in entries.items() if b in host and e.next_token is None}
        if held:
            self._hold(held, config, firsts, final)
            entries = {b: e for b, e in entries.items() if b not in held}
            if not entries:
                return {}
        # while the target runs: the drafter's positions, if it keeps every row
        if depth:
            self.inputs.load_positions(
                self.model.draft_steps[config],
                {b: (firsts[b], len(e.tokens)) for b, e in entries.items()},
            )
        if all(e.next_token is not None for e in entries.values()):
            self._commit_known(entries, config, firsts, depth)
            return {}
        result, after = self._pick(entries, out, firsts, config)
        if depth:
            for b, drafts in self._drafts(
                entries, config, firsts, after, depth
            ).items():
                result[b] = (result[b][0], drafts)
        return result

    def _commit_known(
        self,
        entries: dict[int, Entry],
        config: tuple[int, int],
        firsts: dict[int, int],
        depth: int,
    ):
        """Commit the rows of lanes that all know their next token, and run the drafter on them
        only for its KV cache."""
        for b, e in entries.items():
            assert not e.verify
            self.lanes[b].accept(e.tokens, len(e.tokens), config[1])
        if depth:
            after = {b: [*e.tokens[1:], e.next_token or 0] for b, e in entries.items()}
            self._draft(config, firsts, after)

    def _hold(
        self,
        held: dict[int, Entry],
        config: tuple[int, int],
        firsts: dict[int, int],
        final: ttnn.Tensor | None,
    ):
        """Keep the lanes the host verifies for `finish`, with the logits of their rows: every
        row of a verifying lane, the last one of a prompt."""
        assert self.held is None
        L, T = config
        logits = self.model.full_logits(final, L * T)
        self.host_rows = {
            b: logits[
                b * T + (0 if e.verify else len(e.tokens) - 1) : b * T + len(e.tokens)
            ]
            for b, e in held.items()
        }
        self.held = (held, config, {b: firsts[b] for b in held})

    def finish(self, picked: dict[int, list[int]], depth: int) -> dict[int, list[int]]:
        """Commit the tokens the host picked for the lanes of the last `run` it verifies: a
        verifying lane's accepted drafts and next token, a prompt's next token. Returns their next
        drafts, the drafter's argmax: the host verifies them as a deterministic proposal."""
        assert self.held is not None
        held, config, firsts = self.held
        self.held = None
        self.host_rows = {}
        T = config[1]
        after = {}
        for b, e in held.items():
            tokens = picked[b]
            keep = len(tokens) if e.verify else len(e.tokens)
            self.lanes[b].accept(e.tokens, keep, T)
            after[b] = e.tokens[1:keep] + tokens[-1:]
        if not depth:
            return {b: [] for b in held}
        greedy = {b: replace(e, sampling=None) for b, e in held.items()}
        return self._drafts(greedy, config, firsts, after, depth)

    def _drafts(
        self,
        entries: dict[int, Entry],
        config: tuple[int, int],
        firsts: dict[int, int],
        after: dict[int, list[int]],
        depth: int,
    ) -> dict[int, list[int]]:
        """The drafts after the kept rows of the lanes that sample: the drafter on the rows
        (`_draft`), then chained drafts. While the first draft runs, the host writes the inputs of
        the next graph."""
        L = config[0]
        lists = self._draft(config, firsts, after)
        samplings = {
            b: e.sampling or GREEDY for b, e in entries.items() if e.next_token is None
        }
        for b in samplings:
            self.lanes[b].proposals = []
        goals = {b: self._goal(b, depth) for b in samplings}
        follow = len(samplings) == len(entries)
        if depth > 1:
            self._chain_positions(L, dict.fromkeys(samplings, 0), goals)
        elif follow:
            self._next_target(goals)
        first = self._propose(lists, L, {b: b for b in samplings}, samplings)
        drafting = {b: [t] for b, t in first.items()}
        return self.chain(drafting, depth, L, samplings, follow)

    def _goal(self, lane: int, depth: int) -> int:
        """The drafts a lane makes after its last kept row: `depth`, or its room left."""
        return min(depth, self.model.max_seq_len - self.lanes[lane].position)

    def _chain_positions(
        self, lanes: int, made: dict[int, int], goals: dict[int, int]
    ) -> bool:
        """Write the positions of the chained draft after each lane's `made` drafts. Returns
        whether a lane chains on."""
        spans = {
            b: (self.lanes[b].position + n, 1)
            for b, n in made.items()
            if n + 1 < goals[b]
        }
        if spans:
            self.inputs.load_positions(self.model.draft_steps[lanes,], spans)
        return bool(spans)

    def _next_target(self, goals: dict[int, int]):
        """Write the positions and states of the target step that most likely comes next, while
        the drafter runs: each lane verifies its drafts from its position."""
        rows = {b: 1 + max(1, g) for b, g in goals.items()}
        lanes, width = 1 + max(rows), max(rows.values())
        if not any(c[0] >= lanes and c[1] >= width for c in self.model.steps):
            return
        step = self.model.steps[self.config(lanes, width)]
        self.inputs.load_positions(
            step, {b: (self.lanes[b].position, r) for b, r in rows.items()}
        )
        self.inputs.load_state(step, set(rows))

    def _propose(
        self,
        lists: ttnn.Tensor,
        rows: int,
        picks: dict[int, int],
        samplings: dict[int, Sampling],
    ) -> dict[int, int]:
        """The next draft of each lane from row `picks[b]` of the draft head's lists of `rows`
        rows: the argmax, or drawn from the drafter's distribution, whose proposal joins the
        lane's `proposals`."""
        assert self.model.draft_head is not None
        values, tokens = self.model.draft_head.candidates(lists, rows)
        out = {}
        for b, row in picks.items():
            s = samplings[b]
            have = self.lanes[b].proposals
            if s.greedy:
                token, q = int(tokens[row, 0]), None
            else:
                position = self.lanes[b].position + 1 + len(have)
                token, q = sampling.draw(values[row], tokens[row], s, position)
            have.append((token, q))
            out[b] = token
        return out

    def _pick(
        self,
        entries: dict[int, Entry],
        out: ttnn.Tensor,
        firsts: dict[int, int],
        config: tuple[int, int],
    ):
        """Pick each lane's tokens from the candidates of a target step of `config` and commit
        its kept rows. Returns per lane (the picked tokens, no drafts) and the token
        after each kept row, which the drafter reads."""
        lanes, rows = config
        values, tokens = self.model.head.candidates(out, lanes * rows)
        result: dict[int, tuple[list[int], list[int]]] = {}
        after: dict[int, list[int]] = {}
        for b, e in entries.items():
            n = len(e.tokens)
            # a verifying lane checks every row; otherwise only the last row picks a token
            first = b * rows + (0 if e.verify else n - 1)
            drafts = e.tokens[1:] if e.verify else []
            made = self.lanes[b].proposals
            self.lanes[b].proposals = []
            proposals = [
                made[i][1] if i < len(made) and made[i][0] == d else None
                for i, d in enumerate(drafts)
            ]
            picked = sampling.verify(
                values[first : b * rows + n],
                tokens[first : b * rows + n],
                drafts,
                e.sampling or GREEDY,
                firsts[b] + first - b * rows + 1,
                proposals,
            )
            keep = len(picked) if e.verify else n
            self.lanes[b].accept(e.tokens, keep, rows)
            nxt = e.next_token if e.next_token is not None else picked[-1]
            after[b] = e.tokens[1:keep] + [nxt]
            result[b] = (picked if e.verify else picked[-1:], [])
        return result, after

    def _draft(
        self,
        config: tuple[int, int],
        firsts: dict[int, int],
        after: dict[int, list[int]],
    ):
        """Launch the drafter on the kept rows of the last target step: lane b's rows from
        `firsts[b]`, `after[b]` the token after each. Returns its best pairs."""
        L, T = config
        step = self.model.draft_steps[config]
        spans = {b: (firsts[b], len(t)) for b, t in after.items()}
        tokens: list[int] = []
        for b in range(L):
            t = after.get(b, [0])
            tokens += t + t[-1:] * (T - len(t))  # inactive rows
        self.inputs.load_positions(step, spans)
        self.inputs.load_tokens(step, tokens, target=False)
        self.inputs.load_pick(step, {b: b * T + len(t) - 1 for b, t in after.items()})
        return self.model.launch(("draft", *config, self.sparse))

    def chain(
        self,
        drafts: dict[int, list[int]],
        depth: int,
        lanes: int,
        samplings: dict[int, Sampling] | None = None,
        follow: bool = False,
    ) -> dict[int, list[int]]:
        """Extend each lane's drafts of the token at its position by drafts from the last one, up to
        `depth` or the end of the lane's room, picked as `_propose` does. While a draft runs, the
        host writes the positions of the next one, and after the last one with `follow` those of
        the next target step (`_next_target`): the command queue runs the writes after the
        graph."""
        samplings = samplings or dict.fromkeys(drafts, GREEDY)
        step = self.model.draft_steps.get((lanes,))
        goal = {b: self._goal(b, depth) for b in drafts}
        while True:
            live = [b for b, d in drafts.items() if len(d) < goal[b]]
            if not live:
                return drafts
            assert step is not None
            spans = {b: (self.lanes[b].position + len(drafts[b]) - 1, 1) for b in live}
            self.inputs.load_positions(step, spans)
            tokens = [drafts[b][-1] if b in spans else 0 for b in range(lanes)]
            self.inputs.load_tokens(step, tokens, target=False)
            lists = self.model.launch(("draft", lanes, self.sparse))
            made = {b: len(drafts[b]) for b in live}
            if not self._chain_positions(lanes, made, goal) and follow:
                self._next_target(goal)
            got = self._propose(lists, lanes, {b: b for b in live}, samplings)
            for b in live:
                drafts[b].append(got[b])

    def advance(
        self,
        rows: list[int],
        *,
        verify: bool = False,
        next_token: int | None = None,
        depth: int = 0,
        lane: int = 0,
    ):
        """`run` of one lane: returns its (tokens, drafts), or empty lists when `run` returns
        nothing."""
        out = self.run({lane: Entry(rows, verify, next_token)}, depth)
        return out.get(lane, ([], []))

    def prefill(self, tokens: list[int], stop: int, depth: int = 0, lane: int = 0):
        """Commit the known `tokens` of a lane from its position to `stop`: prefill passes for all
        but the last token of a long span, then the largest steps. With `depth`, the drafter reads
        them too, and drafts `depth` tokens after `stop` if it is the end of `tokens`. Returns the
        last `advance` result."""
        assert stop <= len(tokens)
        s = self.lanes[lane]
        if stop - s.position > PREFILL_MIN:
            s.rewind()  # the pass runs the last step's rows again
        while stop - 1 - s.position >= PREFILL_MIN:
            first = s.position
            end = min(stop - 1, first + PREFILL_ROWS[-1])
            after = tokens[first + 1 : end + 1] if depth else None
            self.model.prefill_pass(tokens[first:end], after, lane)
        out = None
        widths = self.widths(lane)
        while s.position < stop:
            first = s.position
            end = first + max(
                [r for r in widths if first + r <= stop] or [stop - first]
            )
            known = end < len(tokens)
            out = self.advance(
                tokens[first:end],
                next_token=tokens[end] if known else None,
                depth=min(depth, 1) if known else depth,
                lane=lane,
            )
        return out
