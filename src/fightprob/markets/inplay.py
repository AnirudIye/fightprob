"""The market price of a fight at a given moment, read from a venue's trade tape.

Each venue's trades are first turned into prints on one instrument, "fighter A wins":
a row per trade with the price of fighter A it implies and its size. The price at a
moment is then read the same way for every venue.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from fightprob.markets.units import PRICE_SCALE

# Trades print at the bid or at the ask, and a fight has two markets, so single prints a
# few seconds apart can differ by several cents. A short window averages that out.
WINDOW = timedelta(seconds=15)
MAX_STALENESS = timedelta(minutes=5)


def kalshi_prints(links: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Kalshi trades as prints on fighter A: `fight_id`, `ts`, `price_a_e4`, `size_e2`.

    `links` has `fight_id`, `ticker_a` and `ticker_b`. A trade in fighter B's market at
    price p is a trade on fighter A at 1 - p.
    """
    sides = pl.concat(
        [
            links.select("fight_id", ticker="ticker_a", flip=pl.lit(False)),
            links.select("fight_id", ticker="ticker_b", flip=pl.lit(True)),
        ]
    )
    price_a = (
        pl.when(pl.col("flip"))
        .then(PRICE_SCALE - pl.col("yes_price_e4"))
        .otherwise(pl.col("yes_price_e4"))
        .cast(pl.Int64)
    )
    return trades.join(sides, on="ticker").select(
        "fight_id", ts="created_ts", price_a_e4=price_a, size_e2="count_e2"
    )


def polymarket_prints(links: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Polymarket trades as prints on fighter A: `fight_id`, `ts`, `price_a_e4`, `size_e2`.

    `links` has `fight_id`, `slug` and `first_is_a` (whether the market's first outcome
    is fighter A). A trade in the other outcome at price p is a trade on A at 1 - p.
    """
    on_a = (pl.col("outcome_index") == 0) == pl.col("first_is_a")
    price_a = (
        pl.when(on_a).then(pl.col("price_e4")).otherwise(PRICE_SCALE - pl.col("price_e4"))
    ).cast(pl.Int64)
    return trades.join(links.select("fight_id", "slug", "first_is_a"), on="slug").select(
        "fight_id", "ts", price_a_e4=price_a, size_e2="size_e2"
    )


def price_from_prints(
    prints: pl.DataFrame,
    moments: pl.DataFrame,
    *,
    window: timedelta = WINDOW,
    max_staleness: timedelta = MAX_STALENESS,
) -> pl.DataFrame:
    """Market probability that fighter A wins at each row of `moments` (`fight_id`, `ts`).

    `p_market` is the volume-weighted average of the prints in the `window` ending at
    `ts`; `market_trades` counts them. A quiet market falls back to its last print,
    unless that is older than `max_staleness`, in which case there is no price.
    `price_age_s` is how old the newest print used is. No print after `ts` is ever read.
    """
    # One row per instant, so that trades sharing a timestamp are taken together.
    tape = (
        prints.group_by("fight_id", created_ts="ts")
        .agg(
            last_count=pl.col("size_e2").sum(),
            last_value=(pl.col("price_a_e4") * pl.col("size_e2")).sum(),
            trades=pl.len().cast(pl.Int64),
        )
        .sort("created_ts")
        .with_columns(
            cum_count=pl.col("last_count").cum_sum().over("fight_id"),
            cum_value=pl.col("last_value").cum_sum().over("fight_id"),
            cum_trades=pl.col("trades").cum_sum().over("fight_id"),
        )
        .drop("trades")
    )
    opening = tape.select(
        "fight_id",
        "created_ts",
        from_count="cum_count",
        from_value="cum_value",
        from_trades="cum_trades",
    )
    indexed = moments.with_row_index("_row")
    at_moment = indexed.sort("ts").join_asof(
        tape, left_on="ts", right_on="created_ts", by="fight_id", check_sortedness=False
    )
    before_window = (
        indexed.select("_row", "fight_id", _from=pl.col("ts") - window)
        .sort("_from")
        .join_asof(
            opening, left_on="_from", right_on="created_ts", by="fight_id", check_sortedness=False
        )
        .select("_row", "from_count", "from_value", "from_trades")
    )
    count = pl.col("cum_count") - pl.col("from_count").fill_null(0)
    value = pl.col("cum_value") - pl.col("from_value").fill_null(0)
    age = pl.col("ts") - pl.col("created_ts")
    fresh = age <= max_staleness
    return (
        at_moment.join(before_window, on="_row")
        .with_columns(
            p_market=pl.when(count > 0)
            .then(value / count / PRICE_SCALE)
            .when(fresh)
            .then(pl.col("last_value") / pl.col("last_count") / PRICE_SCALE),
            market_trades=(pl.col("cum_trades") - pl.col("from_trades").fill_null(0)).fill_null(0),
            price_age_s=pl.when(fresh).then(age.dt.total_microseconds() / 1e6),
        )
        .sort("_row")
        .select(*moments.columns, "p_market", "market_trades", "price_age_s")
    )


def price_at(
    links: pl.DataFrame,
    trades: pl.DataFrame,
    moments: pl.DataFrame,
    *,
    window: timedelta = WINDOW,
    max_staleness: timedelta = MAX_STALENESS,
) -> pl.DataFrame:
    """The Kalshi price of fighter A at each moment, over both of the fight's markets."""
    priced = price_from_prints(
        kalshi_prints(links, trades), moments, window=window, max_staleness=max_staleness
    )
    return priced.drop("price_age_s")
