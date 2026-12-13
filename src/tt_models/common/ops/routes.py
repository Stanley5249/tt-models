"""Choice of the cores that stream from DRAM, by a model of the load on the NoC links.

A DRAM bank's stream of about 20 GB/s nearly fills a NoC link. The cores are chosen by simulated
annealing with a fixed seed such that concurrent streams share as few links as possible and are
short: the latency of a read counts, because only few reads are in flight.
"""

import functools
import math
import random
from collections import Counter
from dataclasses import dataclass

NOC_X, NOC_Y = 10, 12  # the NoC torus of a Wormhole chip
STEPS = 40000  # annealing steps of a search


def links(source: tuple, target: tuple, noc: int) -> list[tuple]:
    """Links of a transfer between two physical cores.

    NoC 0 routes along +x to the target's column and then along +y, NoC 1 along -y and then along -x.
    """
    (x, y), (tx, ty) = source, target
    out = []

    def walk_x(step):
        nonlocal x
        while x != tx:
            out.append((noc, x, y, "x"))
            x = (x + step) % NOC_X

    def walk_y(step):
        nonlocal y
        while y != ty:
            out.append((noc, x, y, "y"))
            y = (y + step) % NOC_Y

    if noc == 0:
        walk_x(1)
        walk_y(1)
    else:
        walk_y(-1)
        walk_x(-1)
    return out


@dataclass(frozen=True)
class Streams:
    """Per bank b: `workers[b][w]` read from it over NoC w % 2, or get its data from `prefetch[b]`,
    which reads over NoC `prefetch_noc[b]` and writes over the other one."""

    workers: list[list[tuple]]
    prefetch: list[tuple]
    prefetch_noc: list[int]


class _Annealer:
    """Minimizes the overload of the links in two phases: prefetching, and reads by the workers."""

    def __init__(self, banks: list, coords: dict, decode: list, spare: list):
        self.banks, self.coords, self.rng = banks, coords, random.Random(0)
        self.pools = {"worker": sorted(decode), "prefetch": sorted(spare)}
        n = len(banks)
        # keys: ("worker", bank, w), ("prefetch", bank, 0) -> core, ("noc", bank, 0) -> NoC
        workers = self.rng.sample(self.pools["worker"], 2 * n)
        prefetch = self.rng.sample(self.pools["prefetch"], n)
        self.state = {("worker", i % n, i // n): c for i, c in enumerate(workers)}
        self.state |= {("prefetch", b, 0): c for b, c in enumerate(prefetch)}
        self.state |= {("noc", b, 0): b % 2 for b in range(n)}
        self.load: Counter[tuple] = Counter()
        self.cost = 0.0
        for b in range(n):
            self._add(b, 1)

    def _streams(self, bank: int):
        """(phase, links, load) of everything that concerns a bank."""
        at = self.coords
        feeder = at[self.state["prefetch", bank, 0]]
        noc = self.state["noc", bank, 0]
        yield 0, links(self.banks[bank], feeder, noc), 1.0
        for w in range(2):
            worker = at[self.state["worker", bank, w]]
            yield 0, links(feeder, worker, 1 - noc), 0.5
            yield 1, links(self.banks[bank], worker, w), 0.5

    def _add(self, bank: int, sign: int):
        def overload(load):
            return 50 * max(0.0, load - 1) ** 2

        for phase, route, load in self._streams(bank):
            for link in route:
                old = self.load[phase, link]
                new = old + sign * load
                self.load[phase, link] = new  # pyrefly: ignore [unsupported-operation]
                self.cost += overload(new) - overload(old)
                self.cost += sign * 3 * load

    def _change(self, values: dict) -> dict:
        """Set some keys of the state; returns their old values."""
        banks = {key[1] for key in values}
        for b in banks:
            self._add(b, -1)
        old = {key: self.state[key] for key in values}
        self.state.update(values)
        for b in banks:
            self._add(b, 1)
        return old

    def _propose(self) -> dict:
        key = self.rng.choice(list(self.state))
        if key[0] == "noc":
            return {key: 1 - self.state[key]}
        core = self.rng.choice(self.pools[key[0]])
        values = {key: core}
        for other, value in self.state.items():
            if value == core and other[0] == key[0]:
                values[other] = self.state[key]
        values[key] = core
        return values

    def run(self, steps: int):
        best, best_state = self.cost, dict(self.state)
        for step in range(steps):
            temperature = 20 * (1 - step / steps) ** 2 + 0.01
            before = self.cost
            old = self._change(self._propose())
            rise = self.cost - before
            if rise > 0 and self.rng.random() >= math.exp(-rise / temperature):
                self._change(old)
            elif self.cost < best:
                best, best_state = self.cost, dict(self.state)
        self.state = best_state


def choose_streams(banks: list, coords: dict, decode: list, spare: list) -> Streams:
    """coords: {logical core: physical core}; workers come from `decode`, prefetchers from `spare`.

    The search has a fixed seed, so equal inputs give equal streams. It takes about 2.5 s of
    host time per chip, so a process that builds several models, such as the device tests,
    searches once per chip.
    """
    return _choose(
        tuple(banks), tuple(sorted(coords.items())), tuple(decode), tuple(spare)
    )


@functools.cache
def _choose(banks: tuple, coords: tuple, decode: tuple, spare: tuple) -> Streams:
    annealer = _Annealer(list(banks), dict(coords), list(decode), list(spare))
    annealer.run(steps=STEPS)
    state, n = annealer.state, len(banks)
    return Streams(
        [[state["worker", b, w] for w in range(2)] for b in range(n)],
        [state["prefetch", b, 0] for b in range(n)],
        [state["noc", b, 0] for b in range(n)],
    )
