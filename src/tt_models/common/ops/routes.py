"""Choice of the cores that stream from DRAM, by a model of the load on the NoC links.

A DRAM bank's stream of about 20 GB/s nearly fills a NoC link. The cores are chosen by simulated
annealing with a fixed seed such that concurrent streams share as few links as possible and are
short: the latency of a read counts, because only few reads are in flight.
"""

import ast
import hashlib
import math
import os
import random
import tempfile
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

type Coord = tuple[int, int]
type Link = tuple[int, int, int, str]
type State = dict[tuple[str, int, int], Coord | int]

NOC_X, NOC_Y = 10, 12  # the NoC torus of a Wormhole chip
STEPS = 40000  # annealing steps of a search


def remembered[**P, T](search: Callable[P, T]) -> Callable[P, T]:
    """Keep the results of a search on disk, until this file changes.

    The arguments and the result must be literals: numbers, strings, tuples, lists.
    """
    code = Path(__file__).read_bytes()

    def found(*args: P.args, **kwargs: P.kwargs) -> T:
        question = repr((search.__name__, args, sorted(kwargs.items()))).encode()
        digest = hashlib.blake2b(code + question, digest_size=16).hexdigest()
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        file = cache / "tt-models" / "routes" / digest
        try:
            return ast.literal_eval(file.read_text())
        except (OSError, SyntaxError, ValueError):
            answer = search(*args, **kwargs)
        file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=file.parent, delete=False, newline="\n"
        ) as copy:
            copy.write(repr(answer))
        Path(copy.name).replace(file)
        return answer

    return found


def links(source: Coord, target: Coord, noc: int) -> list[Link]:
    """Links of a transfer between two physical cores.

    NoC 0 routes along +x to the target's column and then along +y, NoC 1 along -y and then along -x.
    """
    (x, y), (tx, ty) = source, target
    out: list[Link] = []

    def walk_x(step: int):
        nonlocal x
        while x != tx:
            out.append((noc, x, y, "x"))
            x = (x + step) % NOC_X

    def walk_y(step: int):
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

    workers: list[list[Coord]]
    prefetch: list[Coord]
    prefetch_noc: list[int]


class _Annealer:
    """Minimizes the overload of the links in two phases: prefetching, and reads by the workers."""

    def __init__(
        self,
        banks: list[Coord],
        coords: dict[Coord, Coord],
        decode: list[Coord],
        spare: list[Coord],
    ):
        self.banks, self.coords, self.rng = banks, coords, random.Random(0)
        self.pools = {"worker": sorted(decode), "prefetch": sorted(spare)}
        n = len(banks)
        # keys: ("worker", bank, w), ("prefetch", bank, 0) -> core, ("noc", bank, 0) -> NoC
        workers = self.rng.sample(self.pools["worker"], 2 * n)
        prefetch = self.rng.sample(self.pools["prefetch"], n)
        self.state: State = {
            ("worker", i % n, i // n): c for i, c in enumerate(workers)
        }
        self.state |= {("prefetch", b, 0): c for b, c in enumerate(prefetch)}
        self.state |= {("noc", b, 0): b % 2 for b in range(n)}
        self.load: defaultdict[tuple[int, Link], float] = defaultdict(float)
        self.cost = 0.0
        for b in range(n):
            self._add(b, 1)

    def core(self, kind: str, bank: int, worker: int = 0) -> Coord:
        core = self.state[kind, bank, worker]
        assert isinstance(core, tuple)
        return core

    def noc(self, bank: int) -> int:
        noc = self.state["noc", bank, 0]
        assert isinstance(noc, int)
        return noc

    def _streams(self, bank: int):
        """(phase, links, load) of everything that concerns a bank."""
        at = self.coords
        feeder = at[self.core("prefetch", bank)]
        noc = self.noc(bank)
        yield 0, links(self.banks[bank], feeder, noc), 1.0
        for w in range(2):
            worker = at[self.core("worker", bank, w)]
            yield 0, links(feeder, worker, 1 - noc), 0.5
            yield 1, links(self.banks[bank], worker, w), 0.5

    def _add(self, bank: int, sign: int):
        def overload(load: float):
            return 50 * max(0.0, load - 1) ** 2

        for phase, route, load in self._streams(bank):
            for link in route:
                old = self.load[phase, link]
                new = old + sign * load
                self.load[phase, link] = new
                self.cost += overload(new) - overload(old)
                self.cost += sign * 3 * load

    def _change(self, values: State) -> State:
        """Set some keys of the state; returns their old values."""
        banks = {key[1] for key in values}
        for b in banks:
            self._add(b, -1)
        old = {key: self.state[key] for key in values}
        self.state.update(values)
        for b in banks:
            self._add(b, 1)
        return old

    def _propose(self) -> State:
        key = self.rng.choice(list(self.state))
        if key[0] == "noc":
            return {key: 1 - self.noc(key[1])}
        core = self.rng.choice(self.pools[key[0]])
        values: State = {key: core}
        for other, value in self.state.items():
            if value == core and other[0] == key[0]:
                values[other] = self.state[key]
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


def choose_streams(
    banks: list[Coord],
    coords: dict[Coord, Coord],
    decode: list[Coord],
    spare: list[Coord],
) -> Streams:
    """coords: {logical core: physical core}; workers come from `decode`, prefetchers from `spare`.

    The search has a fixed seed, so equal inputs give equal streams. It takes about 2.5 s of
    host time per chip, so its result is kept on disk.
    """
    workers, prefetch, nocs = _choose(
        tuple(banks), tuple(sorted(coords.items())), tuple(decode), tuple(spare)
    )
    return Streams(workers, prefetch, nocs)


@remembered
def _choose(
    banks: tuple[Coord, ...],
    coords: tuple[tuple[Coord, Coord], ...],
    decode: tuple[Coord, ...],
    spare: tuple[Coord, ...],
) -> tuple[list[list[Coord]], list[Coord], list[int]]:
    annealer = _Annealer(list(banks), dict(coords), list(decode), list(spare))
    annealer.run(steps=STEPS)
    n = len(banks)
    return (
        [[annealer.core("worker", b, w) for w in range(2)] for b in range(n)],
        [annealer.core("prefetch", b) for b in range(n)],
        [annealer.noc(b) for b in range(n)],
    )


type Sources = tuple[tuple[Coord, float], ...]  # banks, and the load from each


@remembered
def spread_streams(
    streams: tuple[Sources, ...],
    coords: tuple[tuple[Coord, Coord], ...],
    pool: tuple[Coord, ...],
    fixed: int = 0,
    steps: int = STEPS,
) -> list[tuple[Coord, int]]:
    """(logical core, NoC) for each stream, such that no link carries much more than the others.

    coords: (logical core, physical core). pool: the logical cores to choose from. The first `fixed` streams get
    the first cores, and NoC i // banks % 2. Like `choose_streams`, this anneals with a fixed seed.
    """
    rng, at, n = random.Random(0), dict(coords), len(streams)
    cores = list(pool)
    nocs = [(i // 12 if i < fixed else i) % 2 for i in range(n)]
    usual = 2 * sum(load for s in streams for _, load in s) / n
    total: defaultdict[Link, float] = defaultdict(float)
    cost = 0.0

    def add(i: int, sign: int) -> None:
        nonlocal cost
        for bank, load in streams[i]:
            route = links(bank, at[cores[i]], nocs[i])
            for link in route:
                old = total[link]
                total[link] = old + sign * load
                cost += (total[link] / usual) ** 4 - (old / usual) ** 4
            cost += sign * 0.01 * len(route) * load / usual

    def change(i: int, j: int) -> None:
        """Swap the cores of two places of the pool, or with i = j the NoC of a stream."""
        both = [k for k in {i, j} if k < n]
        for k in both:
            add(k, -1)
        if i == j:
            nocs[i] ^= 1
        else:
            cores[i], cores[j] = cores[j], cores[i]
        for k in both:
            add(k, 1)

    for i in range(n):
        add(i, 1)
    best, found = cost, list(zip(cores, nocs, strict=False))
    for step in range(steps):
        temperature = 3 * (1 - step / steps) ** 2 + 1e-3
        i = rng.randrange(fixed, n)
        j = i if rng.random() < 0.3 else rng.randrange(fixed, len(cores))
        before = cost
        change(i, j)
        if cost > before and rng.random() >= math.exp((before - cost) / temperature):
            change(i, j)
        elif cost < best:
            best, found = cost, list(zip(cores, nocs, strict=False))
    return found
