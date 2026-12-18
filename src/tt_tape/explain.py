"""Say where and how an output differs from what it should be.

A new kernel that computes something wrong usually does it in a pattern: tiles that it never wrote, tiles that it wrote
to the wrong place, one face of every tile, a factor, or rounding everywhere. `explain` finds such patterns, so that
the first look at a failing check points at a line of the kernel rather than at a count of wrong values.

The last two dimensions are a matrix of tiles. All other dimensions, chips included, are planes of such matrices.

    from tt_tape.explain import assert_close
    assert_close(got, want)  # raises AssertionError with the explanation
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import torch

TILE = 32
FACE = 16
MAP_ROWS = 32  # rows of tiles that a map shows
# Tiles per row of a map. Wider matrices are drawn in groups of columns.
MAP_COLUMNS = 64

# The marks of a tile map.
RIGHT, WRONG, ZERO, NAN, FILL, MOVED, SMALL, FLIPPED = (
    ".",
    "x",
    "0",
    "n",
    "=",
    ">",
    "~",
    "t",
)
LEGEND = {
    RIGHT: "right",
    SMALL: "within 10 times the tolerance",
    WRONG: "wrong",
    ZERO: "zero where it should not be",
    NAN: "NaN or Inf",
    FILL: "one value in the whole tile, as an unwritten buffer has",
    MOVED: "holds another tile of the expected output",
    FLIPPED: "holds its expected tile transposed",
}


@dataclass
class Report:
    """What `explain` found. `ok` when every value is within the tolerance."""

    ok: bool
    wrong: int
    size: int
    lines: list[str] = field(default_factory=list)

    def text(self) -> str:
        return "\n".join(self.lines)


def explain(
    got: torch.Tensor | list[torch.Tensor],
    want: torch.Tensor | list[torch.Tensor],
    *,
    rtol: float = 0.02,
    atol: float | None = None,
    tile: tuple[int, int] | None = None,
) -> Report:
    """Compare `got` with `want`.

    A value is wrong when |got - want| > atol + rtol |want|. atol defaults to 1% of the root mean square of `want`,
    so that values near zero do not count as wrong for rounding. A list stands for the chips of a tensor.
    """
    got, want = _stack(got), _stack(want)
    if got.shape != want.shape:
        return Report(
            False,
            -1,
            want.numel(),
            [f"shape {list(got.shape)}, expected {list(want.shape)}"],
        )
    g, w = got.double(), want.double()
    if g.dim() < 2:
        g, w = g.reshape(1, -1), w.reshape(1, -1)
    finite = w[w.isfinite()]
    scale = float(finite.square().mean().sqrt()) if finite.numel() else 1.0
    atol = 0.01 * scale if atol is None else atol
    limit = atol + rtol * w.abs()
    delta = (g - w).abs()
    bad = ~(delta <= limit) & ~(g.isnan() & w.isnan())  # NaN in got counts as wrong
    wrong = int(bad.sum())
    report = Report(wrong == 0, wrong, w.numel())
    lines = report.lines
    if wrong == 0:
        lines.append(f"all {w.numel()} values within rtol {rtol:g}, atol {atol:.3g}")
        return report
    worst = int(torch.argmax(delta.nan_to_num(nan=math.inf)).item())
    at = list(_unravel(worst, list(w.shape)))
    lines.append(
        f"{wrong} of {w.numel()} values wrong ({100 * wrong / w.numel():.3g}%), rtol {rtol:g}, atol {atol:.3g}. "
        f"Worst at {at}: got {g.flatten()[worst].item():.4g}, expected {w.flatten()[worst].item():.4g}. "
        f"PCC {_pcc(g, w):.5f}"
    )
    if (bad_nan := int((~g.isfinite() & w.isfinite()).sum())) > 0:
        lines.append(
            f"{bad_nan} values are NaN or Inf where finite values are expected"
        )
    th, tw = tile or _tile(list(w.shape))
    planes = w.shape[:-2].numel() if w.dim() > 2 else 1
    rows, cols = w.shape[-2], w.shape[-1]
    g3, w3, bad3, lim3 = (t.reshape(planes, rows, cols) for t in (g, w, bad, limit))
    marks, offsets = _marks(g3, w3, bad3, lim3, th, tw)
    lines += _patterns(g3, w3, bad3, marks, offsets, th, tw, list(w.shape[:-2]))
    lines += _maps(marks, list(w.shape[:-2]), th, tw)
    return report


def assert_close(
    got: torch.Tensor | list[torch.Tensor],
    want: torch.Tensor | list[torch.Tensor],
    **options: float | tuple[int, int] | None,
) -> None:
    """Raise AssertionError with `explain`'s text when `got` differs from `want`."""
    report = explain(got, want, **options)  # pyrefly: ignore[bad-argument-type]
    if not report.ok:
        raise AssertionError("\n" + report.text())


def _stack(t: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(list(t)) if isinstance(t, (list, tuple)) else t


def _unravel(index: int, shape: list[int]) -> list[int]:
    out = []
    for size in reversed(shape):
        out.append(index % size)
        index //= size
    return out[::-1]


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().nan_to_num(), b.flatten().nan_to_num()
    a, b = a - a.mean(), b - b.mean()
    den = float(a.norm() * b.norm())
    return float((a * b).sum()) / den if den else (1.0 if torch.equal(a, b) else 0.0)


def _tile(shape: list[int]) -> tuple[int, int]:
    rows, cols = shape[-2], shape[-1]
    if rows % TILE == 0 and cols % TILE == 0:
        return TILE, TILE
    return 1, min(cols, TILE) if cols % TILE == 0 else cols


def _blocks(t: torch.Tensor, th: int, tw: int) -> torch.Tensor:
    """[P, R, C] -> [P, R/th, C/tw, th, tw], padded to whole tiles."""
    p, r, c = t.shape
    pr, pc = -r % th, -c % tw
    if pr or pc:
        t = torch.nn.functional.pad(
            t, (0, pc, 0, pr), value=float("nan") if t.is_floating_point() else 0
        )
    return t.reshape(p, (r + pr) // th, th, (c + pc) // tw, tw).permute(0, 1, 3, 2, 4)


def _marks(
    g: torch.Tensor,
    w: torch.Tensor,
    bad: torch.Tensor,
    limit: torch.Tensor,
    th: int,
    tw: int,
) -> tuple[list[list[list[str]]], Counter[tuple[int, int]]]:
    """A mark per tile, and how far the tiles marked as moved are from the tiles that they hold."""
    gb, wb, bb, lb = (
        _blocks(g, th, tw),
        _blocks(w, th, tw),
        _blocks(bad.to(torch.uint8), th, tw),
        _blocks(limit, th, tw),
    )
    planes, tr, tc = gb.shape[:3]
    flat_w = wb.reshape(planes, tr * tc, -1)
    stats = [_stats(flat_w[p]) for p in range(planes)]
    out = [[[RIGHT] * tc for _ in range(tr)] for _ in range(planes)]
    offsets: Counter[tuple[int, int]] = Counter()
    for p in range(planes):
        for r in range(tr):
            for c in range(tc):
                if not bb[p, r, c].any():
                    continue
                gt, wt = gb[p, r, c], wb[p, r, c]
                valid = ~wt.isnan()
                gv, wv = gt[valid], wt[valid]
                if not gv.isfinite().all():
                    mark = NAN
                elif (gv == 0).all():
                    mark = ZERO
                elif (gv == gv[0]).all() and not (wv == wv[0]).all():
                    mark = FILL
                elif ((gt - wt).abs()[valid] <= 10 * lb[p, r, c][valid]).all():
                    mark = SMALL
                elif (
                    gt.shape[0] == gt.shape[1]
                    and (((gt.T - wt).abs() <= lb[p, r, c]) | ~valid).all()
                ):
                    mark = FLIPPED
                elif (
                    i := _found(gt, flat_w[p], stats[p], (r, c), tc, lb[p, r, c])
                ) is not None:
                    mark = MOVED
                    offsets[(i // tc - r, i % tc - c)] += 1
                else:
                    mark = WRONG
                out[p][r][c] = mark
    return out, offsets


def _stats(tiles: torch.Tensor) -> torch.Tensor:
    """[N, E] -> [N, 2]: the mean and the root mean square of each tile, NaN read as 0."""
    x = tiles.nan_to_num(nan=0.0)
    return torch.stack([x.mean(1), x.square().mean(1).sqrt()], 1)


def _found(
    gt: torch.Tensor,
    tiles: torch.Tensor,
    stats: torch.Tensor,
    own: tuple[int, int],
    tc: int,
    limit: torch.Tensor,
) -> int | None:
    """The index of a tile of the expected plane that `gt` equals, other than its own.

    Equal tiles have close means and root mean squares, so only those few are compared value by value.
    """
    mine = _stats(gt.reshape(1, -1))
    slack = float(limit.nan_to_num(nan=0.0).mean()) + 1e-12
    distance = (stats - mine).abs().amax(1)
    distance[own[0] * tc + own[1]] = math.inf
    flat = gt.reshape(-1)
    bound = limit.reshape(-1).nan_to_num(nan=math.inf)
    nearest = torch.argsort(distance)[:8]
    for i in nearest[distance[nearest] <= slack].tolist():
        if bool(((tiles[i] - flat).abs().nan_to_num(nan=0.0) <= bound).all()):
            return int(i)
    return None


def _patterns(
    g: torch.Tensor,
    w: torch.Tensor,
    bad: torch.Tensor,
    marks: list[list[list[str]]],
    offsets: Counter[tuple[int, int]],
    th: int,
    tw: int,
    lead: list[int],
) -> list[str]:
    out: list[str] = []
    bb = _blocks(bad.to(torch.uint8), th, tw)
    planes, tr, tc = bb.shape[:3]
    counts = Counter(m for plane in marks for row in plane for m in row)
    tiles = planes * tr * tc
    wrong_tiles = tiles - counts[RIGHT]
    out.append(
        f"{wrong_tiles} of {tiles} tiles of {th}x{tw} differ: "
        + ", ".join(f"{n} {LEGEND[m]}" for m, n in counts.most_common() if m != RIGHT)
    )
    # Where inside a tile the wrong values are: a face, some rows or some columns of every bad tile.
    hit = bb.reshape(-1, th, tw).bool()
    hit = hit[hit.flatten(1).any(1)]
    if hit.numel() and th == TILE and tw == TILE:
        inside = hit.float().mean(0)
        faces = [
            float(inside[r : r + FACE, c : c + FACE].mean())
            for r in (0, FACE)
            for c in (0, FACE)
        ]
        if max(faces) > 0.5 and min(faces) < 0.01:
            which = [i for i, f in enumerate(faces) if f > 0.01]
            out.append(
                f"inside the wrong tiles, only faces {which} differ (faces 0 1 / 2 3, of 16x16)"
            )
        else:
            out += _bands(inside.mean(1), "rows") + _bands(inside.mean(0), "columns")
    # Tiles that hold other tiles: the most common offset says how far the data moved.
    if offsets:
        (dr, dc), n = offsets.most_common(1)[0]
        out.append(
            f"{n} tiles hold the expected tile ({dr:+d}, {dc:+d}) tiles away: tile (r, c) holds (r{dr:+d}, c{dc:+d})"
        )
    small = counts[SMALL] == wrong_tiles
    if not small:
        out += _scale(g, w, bad)
        out += _factors(g, w, bad, "row", -1) + _factors(g, w, bad, "column", -2)
    if small and wrong_tiles:
        out.append(
            "every difference is small and spread out: rounding, math fidelity, a data format or the order of a sum"
        )
    # Planes, for example chips, heads or rows of a batch, that are all right.
    if len(lead) and planes > 1:
        good = [
            p for p in range(planes) if all(m == RIGHT for row in marks[p] for m in row)
        ]
        if good:
            out.append(
                f"right in planes {_ranges(good)} of {planes}, which index the dimensions {lead}"
            )
    return out


def _scale(g: torch.Tensor, w: torch.Tensor, bad: torch.Tensor) -> list[str]:
    """One factor for all wrong values."""
    sel = bad.bool() & g.isfinite() & w.isfinite()
    x, y = w[sel], g[sel]
    if int(sel.sum()) <= 8 or float(x.square().sum()) == 0:
        return []
    alpha = float((x * y).sum() / x.square().sum())
    rest = float((y - alpha * x).norm() / (y.norm() + 1e-30))
    if rest >= 0.02:
        return []
    if abs(alpha) < 0.02:
        return ["the wrong values are zero"]
    if abs(alpha + 1) < 0.02:
        return ["the wrong values have the opposite sign"]
    if abs(alpha - 1) > 0.02:
        return [f"the wrong values are {alpha:.4g} times the expected ones"]
    return []


def _factors(
    g: torch.Tensor, w: torch.Tensor, bad: torch.Tensor, what: str, over: int
) -> list[str]:
    """Whether each wrong row (or column) is its expected row times a factor of its own, as a wrong statistic of a
    norm or a softmax makes it. `over` is the dimension along a row (-1) or a column (-2)."""
    wrong = bad.any(dim=over)
    if int(wrong.sum()) < 2:
        return []
    ok_g, ok_w = g.nan_to_num(), w.nan_to_num()
    norm = ok_w.square().sum(dim=over)
    alpha = (ok_g * ok_w).sum(dim=over) / norm.clamp_min(1e-30)
    rest = (ok_g - alpha.unsqueeze(over) * ok_w).norm(dim=over) / ok_g.norm(
        dim=over
    ).clamp_min(1e-30)
    fits = (rest < 0.02) & (norm > 0) & g.isfinite().all(dim=over)
    if not bool(fits[wrong].all()):
        return []
    factors = alpha[wrong]
    if float(factors.max() - factors.min()) < 0.02 * float(factors.abs().max()):
        return []  # one factor for all, said above
    # The factors of the first plane that has wrong ones, by groups of 8.
    plane = int(torch.nonzero(wrong.reshape(wrong.shape[0], -1).any(1))[0])
    groups = []
    for start in range(0, wrong.shape[1], 8):
        sel = wrong[plane, start : start + 8]
        if bool(sel.any()):
            f = alpha[plane, start : start + 8][sel]
            low, high = float(f.min()), float(f.max())
            span = f"{low:.3g}" if low == high else f"{low:.3g} to {high:.3g}"
            groups.append(
                f"{what}s {start}-{min(start + 8, wrong.shape[1]) - 1}: {span}"
            )
    more = f"; ... {len(groups) - 8} more groups" if len(groups) > 8 else ""
    return [
        f"each wrong {what} is the expected {what} times a factor of its own, as from a wrong sum, scale or "
        f"normalization per {what}. Factors in plane {plane}: "
        + "; ".join(groups[:8])
        + more
    ]


def _bands(share: torch.Tensor, what: str) -> list[str]:
    """Rows or columns of a tile that are wrong in most bad tiles while others are right."""
    if float(share.max()) > 0.5 and float(share.min()) < 0.01:
        which = [i for i, s in enumerate(share.tolist()) if s > 0.01]
        return [f"inside the wrong tiles, only {what} {_ranges(which)} differ"]
    return []


def _ranges(values: list[int]) -> str:
    out: list[str] = []
    start: int | None = None
    for i, v in enumerate(values):
        if start is None:
            start = v
        if i + 1 == len(values) or values[i + 1] != v + 1:
            out.append(f"{start}" if start == v else f"{start}-{v}")
            start = None
    return ", ".join(out)


def _maps(marks: list[list[list[str]]], lead: list[int], th: int, tw: int) -> list[str]:
    """One map per group of equal planes, rows of tiles down and columns of tiles across."""
    out = [
        f"tile map ({th}x{tw} tiles, "
        + ", ".join(
            f"{m} {LEGEND[m]}"
            for m in (RIGHT, SMALL, WRONG, ZERO, NAN, FILL, MOVED, FLIPPED)
        )
        + "):"
    ]
    groups: dict[str, list[int]] = {}
    for p, plane in enumerate(marks):
        groups.setdefault("\n".join("".join(row) for row in plane), []).append(p)
    shown = 0
    for drawing, planes in groups.items():
        if set(drawing) <= {RIGHT, "\n"}:
            continue
        if shown == 4:
            out.append(f"  ... {len(groups) - shown} more different maps")
            break
        shown += 1
        name = f"plane {_ranges(planes)}" + (f" of {lead}" if lead else "")
        out.append(f"  {name}:")
        rows = drawing.split("\n")
        for start in range(0, len(rows[0]), MAP_COLUMNS):
            if len(rows[0]) > MAP_COLUMNS:
                out.append(
                    f"    tile columns {start}-{min(start + MAP_COLUMNS, len(rows[0])) - 1}:"
                )
            for r, row in enumerate(rows[:MAP_ROWS]):
                out.append(f"    {r:4d} {row[start : start + MAP_COLUMNS]}")
            if len(rows) > MAP_ROWS:
                out.append(f"    ... {len(rows) - MAP_ROWS} more rows of tiles")
    return out
