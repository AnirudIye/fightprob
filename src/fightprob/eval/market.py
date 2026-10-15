"""The winner model against live market prices at round breaks."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.markets.inplay import WINDOW, kalshi_prints, price_from_prints
from fightprob.models.logistic import fit_logistic

KEYS = ["fight_id", "after_round"]

# A full round lasts five minutes plus stoppages. The feed logs a few rounds far shorter
# than that, which is impossible, so their end-of-round time cannot be trusted.
MIN_ROUND = timedelta(seconds=295)
MAX_ROUND = timedelta(seconds=720)
# The rules allow one minute between rounds. A checkpoint is always followed by a round,
# so when the feed did not log that round's start, it is taken to be a minute after the bell.
BREAK = timedelta(seconds=60)


def venue_column(venue: str, offset_s: int) -> str:
    return f"p_{venue}_{offset_s:+d}s"


def market_column(offset_s: int) -> str:
    """The Kalshi price column, named as it was before a second venue was added."""
    return venue_column("market", offset_s)


def timed_checkpoints(
    scored: pl.DataFrame, round_times: pl.DataFrame, *, plausible_rounds: bool = False
) -> pl.DataFrame:
    """Checkpoints with a logged end-of-round bell: adds `bell_ts` and `next_start_ts`.

    The checkpoint after round k is timed by the feed's end-of-round timestamp for
    round k, and `next_start_ts` is round k + 1's logged start, or `BREAK` after the bell
    if that is not logged. With `plausible_rounds`, checkpoints whose round was logged
    shorter or longer than a real round can be are dropped.
    """
    bells = round_times.select(
        "fight_id",
        after_round="round",
        bell_ts="end_ts",
        round_length=pl.col("end_ts") - pl.col("start_ts"),
    )
    next_starts = round_times.select(
        "fight_id", after_round=pl.col("round") - 1, next_start_ts="start_ts"
    )
    timed = (
        scored.join(bells, on=KEYS)
        .join(next_starts, on=KEYS, how="left")
        .filter(pl.col("bell_ts").is_not_null())
        .with_columns(pl.col("next_start_ts").fill_null(pl.col("bell_ts") + BREAK))
    )
    if plausible_rounds:
        timed = timed.filter(pl.col("round_length").is_between(MIN_ROUND, MAX_ROUND))
    return timed.drop("round_length")


def attach_prices(
    timed: pl.DataFrame,
    prints: pl.DataFrame,
    offsets_s: Sequence[int],
    *,
    venue: str = "market",
    window: timedelta = WINDOW,
) -> pl.DataFrame:
    """Add one venue's price at each checkpoint, one column per offset from the bell.

    Offsets are seconds from the bell: before it the market has not yet seen the whole
    round, and after it the price is never read later than the start of the next
    round. A checkpoint where the venue has no recent trade keeps a null price.
    """
    for offset in offsets_s:
        moment = pl.col("bell_ts") + timedelta(seconds=offset)
        moments = timed.select(*KEYS, ts=pl.min_horizontal(moment, "next_start_ts"))
        prices = price_from_prints(prints, moments, window=window)
        timed = timed.join(
            prices.select(*KEYS, pl.col("p_market").alias(venue_column(venue, offset))), on=KEYS
        )
    return timed


def attach_market_prices(
    scored: pl.DataFrame,
    round_times: pl.DataFrame,
    links: pl.DataFrame,
    trades: pl.DataFrame,
    offsets_s: Sequence[int],
    *,
    window: timedelta = WINDOW,
) -> pl.DataFrame:
    """Add the Kalshi price at each checkpoint, one column per offset from the bell.

    Checkpoints without a Kalshi market, a logged bell or a plausible round length are
    dropped; a checkpoint with no recent trade keeps a null price.
    """
    timed = timed_checkpoints(
        scored.join(links.select("fight_id"), on="fight_id", how="semi"),
        round_times,
        plausible_rounds=True,
    )
    priced = attach_prices(timed, kalshi_prints(links, trades), offsets_s, window=window)
    return priced.drop("next_start_ts")


def log_odds(column: str) -> pl.Expr:
    p = pl.col(column).clip(1e-4, 1 - 1e-4)
    return (p / (1 - p)).log()


def blend(first: str, second: str) -> pl.Expr:
    """Equal-weight average of two probabilities in log-odds. Nothing is fitted."""
    return 1 / (1 + (-(log_odds(first) + log_odds(second)) / 2).exp())


def fit_anchor(
    scored: pl.DataFrame, columns: Sequence[str], l2: float = 1.0
) -> NDArray[np.float64]:
    """Weights of a no-intercept logistic regression on the log-odds of the named columns.

    Fitted on market prices and the model together, it says how much weight the model
    earns once the price is known. With no intercept, swapping the fighters flips the
    combined probability exactly.
    """
    features = scored.select([log_odds(column).alias(column) for column in columns]).to_numpy()
    return fit_logistic(features, scored["a_won"].cast(pl.Float64).to_numpy(), l2)


def anchored(columns: Sequence[str], weights: Sequence[float]) -> pl.Expr:
    """The combined probability for weights from `fit_anchor`."""
    total = pl.sum_horizontal(
        [log_odds(column) * float(weight) for column, weight in zip(columns, weights, strict=True)]
    )
    return 1 / (1 + (-total).exp())
