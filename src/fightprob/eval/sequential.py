"""A confidence sequence: an interval for a running mean that holds at every look at once.

A bootstrap interval is valid for one look. A scorecard read again after every card needs bounds
that stay valid however often they are read, and those are wider.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def confidence_sequence(
    values: NDArray[Any], low: float, high: float, alpha: float = 0.05, cap: float = 0.5
) -> tuple[Array, Array]:
    """Lower and upper bounds after each value, for the running mean of their conditional means.

    The predictable plug-in empirical-Bernstein sequence of Waudby-Smith and Ramdas (2023,
    Theorem 2), intersected over time. With probability `1 - alpha` the mean lies inside every
    interval at once. The guarantee rests on every value lying in `[low, high]`.
    """
    raw = np.asarray(values, dtype=np.float64)
    if not ((raw >= low) & (raw <= high)).all():
        raise ValueError(f"a value lies outside [{low}, {high}]")
    x = (raw - low) / (high - low)
    t = np.arange(1, x.size + 1)
    mean = (0.5 + np.cumsum(x)) / (t + 1)
    before = np.concatenate([[0.5], mean[:-1]])
    spread = (0.25 + np.cumsum((x - mean) ** 2)) / (t + 1)
    spread_before = np.concatenate([[0.25], spread[:-1]])
    bet = np.minimum(np.sqrt(2 * np.log(2 / alpha) / (spread_before * t * np.log(1 + t))), cap)
    centre = np.cumsum(bet * x) / np.cumsum(bet)
    variance = 4 * (x - before) ** 2 * (-np.log(1 - bet) - bet) / 4
    margin = (np.log(2 / alpha) + np.cumsum(variance)) / np.cumsum(bet)
    lower = np.maximum.accumulate(np.clip(centre - margin, 0, 1))
    upper = np.minimum.accumulate(np.clip(centre + margin, 0, 1))
    return low + lower * (high - low), low + upper * (high - low)


def asymptotic_sequence(
    values: NDArray[Any], alpha: float = 0.05, tuned_for: int = 500, first: int = 20
) -> tuple[Array, Array]:
    """Lower and upper bounds after each value that hold at every look at once, approximately.

    The asymptotic confidence sequence of Waudby-Smith, Arbour, Sinha, Kennedy and Ramdas
    (2024): Robbins' normal-mixture boundary around the running mean, scaled by the running
    standard deviation. It is exact for Gaussian values of known spread and an approximation
    otherwise, as a bootstrap interval is for one look, so check it on values like the ones it
    will read. It needs no bounds, which is why it is far narrower than `confidence_sequence`.
    `tuned_for` is the number of values at which it is narrowest; there is no interval before
    `first` values.
    """
    x = np.asarray(values, dtype=np.float64)
    t = np.arange(1, x.size + 1)
    mean = np.cumsum(x) / t
    spread = np.sqrt(np.maximum(np.cumsum(x**2) / t - mean**2, 0) * t / np.maximum(t - 1, 1))
    rate = (-2 * np.log(alpha) + np.log(1 - 2 * np.log(alpha))) / tuned_for
    margin = spread * np.sqrt(
        2 * (t * rate + 1) / (t**2 * rate) * np.log(np.sqrt(t * rate + 1) / alpha)
    )
    margin[: first - 1] = np.inf
    return mean - margin, mean + margin
