"""Paper trades for when the model and one venue agree and the other venue is the outlier.

At a round break the model has seen the whole round. If its probability sits close to
one venue's price and far from the other's, the far venue is treated as mispriced: the
fighter it underprices is bought there, and optionally the other fighter is bought on
the near venue as a hedge. Positions are held until the fight is settled.

This is a simulation on recorded trades. Nothing here can place an order. Neither venue
keeps past order books, so an order is filled only against prices that were provably
on offer after the signal: a later trade in which someone else bought the same fighter
at or below the limit. That liquidity went to them, so fills here are an upper bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from fightprob.markets.fees import TAKER_RATE_E4, quadratic_fee_e4
from fightprob.markets.units import PRICE_SCALE

Json = dict[str, Any]

KALSHI, POLYMARKET = "kalshi", "polymarket"
POLYMARKET_TAKER_RATE_E4 = 500  # 0.05, the sports rate on 12 October 2026

# Rules: which checkpoints become trades.
OUTLIER = "outlier"  # the model is close to one venue and far from the other
GAP = "gap"  # the two venues are far apart; the model is not consulted
MODEL = "model"  # the model is far from Kalshi; the second venue is not consulted
RULES = (OUTLIER, GAP, MODEL)


@dataclass(frozen=True)
class Settings:
    rule: str = OUTLIER
    close: float = 0.05  # the model is within this of the near venue
    far: float = 0.10  # and at least this far from the other
    scan_offsets_s: tuple[int, ...] = (10, 20, 30, 40, 50, 60)  # seconds after the bell
    max_price_age_s: float = 60.0  # a venue's newest trade must be this recent
    stake: float = 100.0  # dollars committed per leg at the price seen
    latency_s: float = 2.0  # from signal to the order reaching the venue
    fill_window_s: float = 20.0  # how long the order may be filled
    slippage: float = 0.02  # the limit is the price seen plus this
    polymarket_rate_e4: int = POLYMARKET_TAKER_RATE_E4

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        if not 0 <= self.close < self.far <= 1:
            raise ValueError("need 0 <= close < far <= 1")
        if self.stake <= 0 or self.latency_s < 0 or self.fill_window_s <= 0 or self.slippage < 0:
            raise ValueError("stake and fill window must be positive, delays not negative")


def kalshi_asks(links: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Prices at which takers bought each fighter on Kalshi: fight, time, side, price, size.

    A taker who buys YES in a fighter's market buys that fighter at the YES price; one
    who buys NO buys the opponent at one dollar minus it.
    """
    sides = pl.concat(
        [
            links.select("fight_id", ticker="ticker_a", own=pl.lit("a"), other=pl.lit("b")),
            links.select("fight_id", ticker="ticker_b", own=pl.lit("b"), other=pl.lit("a")),
        ]
    )
    bought_yes = pl.col("taker_book_side") == "bid"
    return trades.join(sides, on="ticker").select(
        "fight_id",
        ts="created_ts",
        side=pl.when(bought_yes).then(pl.col("own")).otherwise(pl.col("other")),
        price_e4=pl.when(bought_yes)
        .then(pl.col("yes_price_e4"))
        .otherwise(PRICE_SCALE - pl.col("yes_price_e4"))
        .cast(pl.Int64),
        size_e2="count_e2",
    )


def polymarket_asks(links: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Prices at which takers bought each fighter on Polymarket.

    A taker who sells an outcome at p trades against a resting bid, which is the same
    order as an offer of the other outcome at 1 - p.
    """
    joined = trades.join(links.select("fight_id", "slug", "first_is_a"), on="slug")
    bought_first = (pl.col("outcome_index") == 0) == pl.col("taker_bought")
    return joined.select(
        "fight_id",
        "ts",
        side=pl.when(bought_first == pl.col("first_is_a")).then(pl.lit("a")).otherwise(pl.lit("b")),
        price_e4=pl.when(pl.col("taker_bought"))
        .then(pl.col("price_e4"))
        .otherwise(PRICE_SCALE - pl.col("price_e4"))
        .cast(pl.Int64),
        size_e2="size_e2",
    )


def taker_fee_e4(venue: str, price_e4: int, count_e2: int, settings: Settings) -> int:
    """Taker fee in 1e-4 dollars. Kalshi rounds up to the cent, Polymarket to 1e-4."""
    if venue == KALSHI:
        return quadratic_fee_e4(TAKER_RATE_E4, price_e4, count_e2)
    return quadratic_fee_e4(settings.polymarket_rate_e4, price_e4, count_e2, quantum_e4=1)
