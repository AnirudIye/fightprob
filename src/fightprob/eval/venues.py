"""The winner model beside two venues' live prices: Kalshi and Polymarket at round breaks."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from itertools import combinations

import polars as pl

from fightprob.eval.market import attach_prices, timed_checkpoints
from fightprob.markets.inplay import WINDOW

VENUES = ("kalshi", "polymarket")


def attach_venue_prices(
    scored: pl.DataFrame,
    round_times: pl.DataFrame,
    prints: dict[str, pl.DataFrame],
    offsets_s: Sequence[int],
    *,
    window: timedelta = WINDOW,
) -> pl.DataFrame:
    """Checkpoints with a trustworthy bell, plus each venue's price at each offset.

    `prints` maps a venue name to its prints on fighter A. A checkpoint where a venue
    has no recent trade keeps a null for that venue; nothing is dropped for it here.
    """
    timed = timed_checkpoints(scored, round_times, plausible_rounds=True)
    for venue, venue_prints in prints.items():
        timed = attach_prices(timed, venue_prints, offsets_s, venue=venue, window=window)
    return timed


def agreement(scored: pl.DataFrame, columns: dict[str, str]) -> pl.DataFrame:
    """How far apart the named probability columns are, pair by pair.

    One row per pair: the share of checkpoints where both pick the same fighter, the
    mean absolute difference in probability, and how often they differ by more than
    five and ten points.
    """
    rows = []
    for (first, a), (second, b) in combinations(columns.items(), 2):
        gap = (pl.col(a) - pl.col(b)).abs()
        rows.append(
            scored.select(
                pair=pl.lit(f"{first} / {second}"),
                same_pick=((pl.col(a) > 0.5) == (pl.col(b) > 0.5)).mean(),
                mean_gap=gap.mean(),
                over_5_points=(gap > 0.05).mean(),
                over_10_points=(gap > 0.10).mean(),
            )
        )
    return pl.concat(rows)


def all_agree(columns: Sequence[str]) -> pl.Expr:
    """True where every named column picks the same fighter."""
    picks = [pl.col(column) > 0.5 for column in columns]
    return pl.all_horizontal(picks) | ~pl.any_horizontal(picks)
