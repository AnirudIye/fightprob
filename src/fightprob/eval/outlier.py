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
from datetime import timedelta
from typing import Any

import polars as pl

from fightprob.eval.market import KEYS
from fightprob.markets.fees import TAKER_RATE_E4, quadratic_fee_e4
from fightprob.markets.inplay import WINDOW, price_from_prints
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


def scan(
    timed: pl.DataFrame,
    prints: dict[str, pl.DataFrame],
    settings: Settings,
    *,
    model: str = "p_stack",
    window: timedelta = WINDOW,
) -> pl.DataFrame:
    """Every look at every checkpoint: the model beside both venues' fresh prices.

    `timed` has the checkpoints with `bell_ts` and `next_start_ts`. A look at or after
    the start of the next round is dropped, and so is one where either venue's newest
    trade is older than the settings allow, because an old print is not a live quote.
    """
    looks = pl.concat(
        [
            timed.select(
                *KEYS,
                "next_start_ts",
                p_model=pl.col(model),
                look_s=pl.lit(offset, dtype=pl.Int32),
                ts=pl.col("bell_ts") + timedelta(seconds=offset),
            )
            for offset in settings.scan_offsets_s
        ]
    ).filter(pl.col("next_start_ts").is_null() | (pl.col("ts") < pl.col("next_start_ts")))
    for venue in (KALSHI, POLYMARKET):
        priced = price_from_prints(
            prints[venue], looks.select(*KEYS, "look_s", "ts"), window=window
        )
        looks = looks.join(
            priced.select(
                *KEYS,
                "look_s",
                pl.col("p_market").alias(f"p_{venue}"),
                pl.col("price_age_s").alias(f"age_{venue}"),
            ),
            on=[*KEYS, "look_s"],
        )
    fresh = [pl.col(f"age_{venue}") <= settings.max_price_age_s for venue in (KALSHI, POLYMARKET)]
    return looks.filter(pl.all_horizontal(fresh)).sort(*KEYS, "look_s")


def signals(looks: pl.DataFrame, settings: Settings) -> pl.DataFrame:
    """The first look at each checkpoint where the rule fires, with what to buy and where.

    `far_venue` is where the main leg is bought and `side` the fighter bought there;
    the hedge is the other fighter on `near_venue`. `seen_far` and `seen_near` are the
    prices of those two purchases as the venues showed them at the signal.
    """
    model, kalshi, polymarket = pl.col("p_model"), pl.col("p_kalshi"), pl.col("p_polymarket")
    to_kalshi, to_polymarket = (model - kalshi).abs(), (model - polymarket).abs()
    if settings.rule == OUTLIER:
        polymarket_far = (to_kalshi <= settings.close) & (to_polymarket >= settings.far)
        kalshi_far = (to_polymarket <= settings.close) & (to_kalshi >= settings.far)
        reference = model
    elif settings.rule == GAP:
        # No model: buy fighter A where A is cheaper. Which venue is right is unknown.
        gap = (kalshi - polymarket).abs() >= settings.far
        polymarket_far, kalshi_far = gap & (polymarket < kalshi), gap & (kalshi < polymarket)
        reference = pl.max_horizontal(kalshi, polymarket)
    else:
        kalshi_far, polymarket_far = to_kalshi >= settings.far, pl.lit(False)
        reference = model
    far_price = pl.when(kalshi_far).then(kalshi).otherwise(polymarket)
    near_price = pl.when(kalshi_far).then(polymarket).otherwise(kalshi)
    buy_a = far_price < reference
    return (
        looks.filter(kalshi_far | polymarket_far)
        .with_columns(
            far_venue=pl.when(kalshi_far).then(pl.lit(KALSHI)).otherwise(pl.lit(POLYMARKET)),
            near_venue=pl.when(kalshi_far).then(pl.lit(POLYMARKET)).otherwise(pl.lit(KALSHI)),
            side=pl.when(buy_a).then(pl.lit("a")).otherwise(pl.lit("b")),
            seen_far=pl.when(buy_a).then(far_price).otherwise(1 - far_price),
            seen_near=pl.when(buy_a).then(1 - near_price).otherwise(near_price),
        )
        .sort(*KEYS, "look_s")
        .unique(subset=KEYS, keep="first", maintain_order=True)
    )
