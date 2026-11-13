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
