"""The model's probability that a fight goes the distance, against Kalshi's distance market.

Kalshi's "To Go The Distance" contracts (`KXUFCDISTANCE`) pay a dollar if the fight reaches
the judges. At each round break the model already estimates that probability, from the
finish risk of every round still to come. The market's event code is the same as the
winner market's (`KXUFCDISTANCE-26AUG18FAZBRI`, `KXUFCFIGHT-26AUG18FAZBRI`), which links it
to the fight.

Paper trades use the same fills as the others (`strategies.execute`): "goes the distance"
is fighter A's side, so a yes contract is bought as side "a" and settles on the fight
reaching the judges.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

import numpy as np
import polars as pl

from fightprob.markets.fees import TAKER_RATE_E4, quadratic_fee_e4
from fightprob.markets.units import PRICE_SCALE

Json = dict[str, Any]
SERIES = "KXUFCDISTANCE"


def link_markets(markets: pl.DataFrame, kalshi_fights: pl.DataFrame) -> pl.DataFrame:
    """Each distance market's ticker with the fight it is on, matched by event code."""
    code = pl.col("event_ticker").str.replace(r"^[A-Z]+-", "")
    fights = kalshi_fights.select("fight_id", code=code)
    return markets.select("ticker", code=code).join(fights, on="code").select("ticker", "fight_id")


def prints(trades: pl.DataFrame, links: pl.DataFrame) -> pl.DataFrame:
    """Trades as prints on "goes the distance": `fight_id`, `ts`, `price_a_e4`, `size_e2`."""
    return trades.join(links, on="ticker").select(
        "fight_id", ts="created_ts", price_a_e4="yes_price_e4", size_e2="count_e2"
    )


def asks(trades: pl.DataFrame, links: pl.DataFrame) -> pl.DataFrame:
    """Purchases: side "a" bought "goes the distance" at the yes price, side "b" a finish
    at one dollar minus it."""
    bought_yes = pl.col("taker_book_side") == "bid"
    return trades.join(links, on="ticker").select(
        "fight_id",
        ts="created_ts",
        side=pl.when(bought_yes).then(pl.lit("a")).otherwise(pl.lit("b")),
        price_e4=pl.when(bought_yes)
        .then(pl.col("yes_price_e4"))
        .otherwise(PRICE_SCALE - pl.col("yes_price_e4"))
        .cast(pl.Int64),
        size_e2="count_e2",
    )


def outcomes(fights: pl.DataFrame, round_times: pl.DataFrame) -> pl.DataFrame:
    """Fights that ended by decision (went the distance) or by a finish, with their first
    bell and end, in the shape `strategies.execute` settles against (`a_won`: went the
    distance)."""
    span = round_times.group_by("fight_id").agg(
        bell_ts=pl.col("start_ts").min(), end_ts=pl.max_horizontal("start_ts", "end_ts").max()
    )
    return (
        fights.filter(pl.col("method_class").is_in(["decision", "ko_tko", "submission"]))
        .select("fight_id", "event_date", a_won=pl.col("method_class") == "decision")
        .join(span, on="fight_id")
        .drop_nulls(["bell_ts", "end_ts"])
    )


def calibration(frame: pl.DataFrame, price: str, went: str, width: float = 0.2) -> pl.DataFrame:
    """Share that went the distance, by bucket of the price, beside the mean price."""
    return (
        frame.drop_nulls(price)
        .with_columns(bucket=(pl.col(price) / width).floor() * width)
        .group_by("bucket")
        .agg(n=pl.len(), price=pl.col(price).mean(), went=pl.col(went).cast(pl.Float64).mean())
        .sort("bucket")
    )


def signals(timed: pl.DataFrame, *, gap: float, model: str = "p_distance") -> list[Json]:
    """At each round break where the model gives "goes the distance" at least `gap` more
    than the market (`p_market`), buy it at the market's price. `timed` has `fight_id`,
    `ts`, the model's column and `p_market`."""
    chosen = timed.drop_nulls(["p_market", model]).filter(pl.col(model) - pl.col("p_market") >= gap)
    return [
        {"fight_id": row["fight_id"], "ts": row["ts"], "venue": "kalshi", "side": "a",
         "seen": row["p_market"]}
        for row in chosen.iter_rows(named=True)
    ]  # fmt: skip


def capped_takes(
    found: Sequence[Json],
    offers: pl.DataFrame,
    settled: pl.DataFrame,
    *,
    cap: float,
    window_s: float = 300.0,
    latency_s: float = 2.0,
    slippage: float = 0.02,
) -> pl.DataFrame:
    """Each signal takes every later purchase of its side at no more than the price seen
    plus `slippage`, within `window_s`, until it has spent `cap` dollars; taker fees; held to
    settlement. This is the most the signal could have bought, since those trades went to
    someone else."""
    won = dict(settled.select("fight_id", "a_won").iter_rows())
    dates = dict(settled.select("fight_id", "event_date").iter_rows())
    by_fight = {key[0]: part for key, part in offers.partition_by("fight_id", as_dict=True).items()}
    rows = []
    for signal in found:
        fight = signal["fight_id"]
        if fight not in won or fight not in by_fight:
            continue
        start = signal["ts"] + timedelta(seconds=latency_s)
        taken = (
            by_fight[fight]
            .filter(
                (pl.col("side") == signal["side"])
                & (pl.col("ts") > start)
                & (pl.col("ts") <= start + timedelta(seconds=window_s))
                & (pl.col("price_e4") <= round((signal["seen"] + slippage) * PRICE_SCALE))
            )
            .sort("ts")
        )
        prices = taken["price_e4"].to_numpy() / PRICE_SCALE
        sizes = taken["size_e2"].to_numpy() / 100
        if len(sizes) == 0:
            continue
        before = np.concatenate([[0.0], np.cumsum(prices * sizes)[:-1]])
        sizes = np.clip((cap - before) / prices, 0.0, sizes)
        contracts = float(sizes.sum())
        if contracts <= 0:
            continue
        paid = float((prices * sizes).sum())
        fee = (
            sum(
                quadratic_fee_e4(TAKER_RATE_E4, round(p * PRICE_SCALE), round(s * 100))
                for p, s in zip(prices, sizes, strict=True)
                if s > 0
            )
            / PRICE_SCALE
        )
        payoff = contracts if won[fight] == (signal["side"] == "a") else 0.0
        rows.append(
            {
                "fight_id": fight,
                "ts": signal["ts"],
                "event_date": dates[fight],
                "seen": signal["seen"],
                "contracts": contracts,
                "cost": paid + fee,
                "pnl": payoff - paid - fee,
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()
