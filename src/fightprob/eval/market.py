"""The winner model against the live Kalshi price at round breaks."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta

import polars as pl

from fightprob.markets.inplay import WINDOW, price_at

KEYS = ["fight_id", "after_round"]


def market_column(offset_s: int) -> str:
    return f"p_market_{offset_s:+d}s"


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

    The checkpoint after round k is timed by the feed's end-of-round timestamp for
    round k. Offsets are seconds from that bell: before it the market has not yet seen
    the whole round, and after it the price is never read later than the start of the
    next round. Checkpoints without a Kalshi market or a logged bell are dropped; a
    checkpoint with no recent trade keeps a null price.
    """
    bells = round_times.select("fight_id", after_round="round", bell_ts="end_ts")
    next_starts = round_times.select(
        "fight_id", after_round=pl.col("round") - 1, next_start_ts="start_ts"
    )
    timed = (
        scored.join(links.select("fight_id"), on="fight_id", how="semi")
        .join(bells, on=KEYS)
        .join(next_starts, on=KEYS, how="left")
        .filter(pl.col("bell_ts").is_not_null())
    )
    for offset in offsets_s:
        moment = pl.col("bell_ts") + timedelta(seconds=offset)
        moments = timed.select(*KEYS, ts=pl.min_horizontal(moment, "next_start_ts"))
        prices = price_at(links, trades, moments, window=window)
        timed = timed.join(
            prices.select(*KEYS, pl.col("p_market").alias(market_column(offset))), on=KEYS
        )
    return timed.drop("next_start_ts")


def blend(first: str, second: str) -> pl.Expr:
    """Equal-weight average of two probabilities in log-odds. Nothing is fitted."""

    def log_odds(column: str) -> pl.Expr:
        p = pl.col(column).clip(1e-4, 1 - 1e-4)
        return (p / (1 - p)).log()

    return 1 / (1 + (-(log_odds(first) + log_odds(second)) / 2).exp())
