"""Tell a change of the time from noise, and say when more runs are needed."""

import math
import statistics
from dataclasses import dataclass

USUAL_SPREAD = 0.001  # of a step, between two runs of the same code in a warm process
WEIGHT = 4  # how many runs the usual spread counts for
SURE = 2.6  # standard errors, about 99%


@dataclass(frozen=True)
class Least:
    """The smallest change that matters, such as `0.3%` of a step or `0.1ms`."""

    text: str

    def ms(self, step: float) -> float:
        """The same in ms, for a step that takes `step` ms."""
        if self.text.endswith("ms"):
            return float(self.text.removesuffix("ms"))
        return float(self.text.removesuffix("%")) / 100 * step


@dataclass(frozen=True)
class Change:
    """How a variant's time differs from the base, in ms."""

    ms: float
    margin: float

    def verdict(self, least: float) -> str:
        """Which side of `least` the whole interval lies on."""
        low, high = self.ms - self.margin, self.ms + self.margin
        if high < -least:
            return "faster"
        if low > least:
            return "slower"
        if -least < low and high < least:
            return "same"
        return "unclear"


def differences(base: list[list[float]], runs: list[list[float]]) -> list[float]:
    """For every run, the trimmed mean over its steps of the time minus the base's time of the same step."""
    usual = [statistics.median(step) for step in zip(*base, strict=True)]
    return [_trimmed([a - b for a, b in zip(run, usual, strict=True)]) for run in runs]


def change(base: list[list[float]], runs: list[list[float]]) -> Change:
    """Compare runs that computed the same steps."""
    zero, moved = differences(base, base), differences(base, runs)
    usual = USUAL_SPREAD * statistics.mean(statistics.mean(run) for run in base)
    squares = sum((x - statistics.mean(xs)) ** 2 for xs in (zero, moved) for x in xs)
    freedom = len(zero) + len(moved) - 2
    variance = (WEIGHT * usual**2 + squares) / (WEIGHT + freedom)
    if freedom:  # on a noisy host, the usual spread says nothing
        variance = max(variance, squares / freedom)
    error = math.sqrt(variance * (1 / len(zero) + 1 / len(moved)))
    return Change(statistics.mean(moved) - statistics.mean(zero), SURE * error)


def _trimmed(values: list[float]) -> float:
    """The mean without the 5% at each end, where the host was interrupted."""
    cut = len(values) // 20
    return statistics.mean(sorted(values)[cut : len(values) - cut])
