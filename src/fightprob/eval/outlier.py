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

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from fightprob.eval.market import KEYS
from fightprob.markets.fees import TAKER_RATE_E4, quadratic_fee_e4
from fightprob.markets.inplay import WINDOW, price_from_prints
from fightprob.markets.units import COUNT_SCALE, PRICE_SCALE

Json = dict[str, Any]

KALSHI, POLYMARKET = "kalshi", "polymarket"
POLYMARKET_TAKER_RATE_E4 = 500  # 0.05, the sports rate on 12 October 2026
_ASK_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "fight_id": pl.String,
    "ts": pl.Datetime("us", "UTC"),
    "side": pl.String,
    "price_e4": pl.Int64,
    "size_e2": pl.Int64,
}

# Rules: which checkpoints become trades.
OUTLIER = "outlier"  # the model is close to one venue and far from the other
GAP = "gap"  # the two venues are far apart; the model is not consulted
MODEL = "model"  # the model is far from one venue; the other venue is not consulted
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
    against: str = KALSHI  # the venue the `model` rule trades on

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        if not 0 <= self.close < self.far <= 1:
            raise ValueError("need 0 <= close < far <= 1")
        if self.against not in (KALSHI, POLYMARKET):
            raise ValueError(f"against must be {KALSHI} or {POLYMARKET}")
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
    """Every look at every checkpoint: the model beside the venues' fresh prices.

    `timed` has the checkpoints with `bell_ts` and `next_start_ts`. A look at or after
    the start of the next round is dropped, and so is one where a venue the rule needs
    has no trade as recent as the settings ask, because an old print is not a live
    quote. The `model` rule needs only the venue it trades on; the others need both.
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
    needed = (settings.against,) if settings.rule == MODEL else (KALSHI, POLYMARKET)
    for venue in (KALSHI, POLYMARKET):
        if venue not in prints:
            if venue in needed:
                raise ValueError(f"the {settings.rule} rule needs {venue} prints")
            nothing = pl.lit(None, dtype=pl.Float64)
            looks = looks.with_columns(nothing.alias(f"p_{venue}"), nothing.alias(f"age_{venue}"))
            continue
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
    fresh = [pl.col(f"age_{venue}") <= settings.max_price_age_s for venue in needed]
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
    elif settings.against == KALSHI:
        kalshi_far, polymarket_far = to_kalshi >= settings.far, pl.lit(False)
        reference = model
    else:
        kalshi_far, polymarket_far = pl.lit(False), to_polymarket >= settings.far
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


_NOTHING: Json = {
    "signals": 0,
    "traded": 0,
    "fights": 0,
    "cost": 0.0,
    "fees": 0.0,
    "pnl": 0.0,
    "return_on_cost": None,
    "winners": 0,
    "pnl_low": None,
    "pnl_high": None,
}


@dataclass(frozen=True)
class Leg:
    venue: str
    side: str
    wanted_e2: int
    filled_e2: int = 0
    cost_e4: int = 0  # dollars paid for the contracts, in 1e-4 dollars
    fee_e4: int = 0
    payoff_e4: int = 0  # dollars received at settlement
    last_fill: datetime | None = None

    @property
    def pnl_e4(self) -> int:
        return self.payoff_e4 - self.cost_e4 - self.fee_e4

    @property
    def average_price(self) -> float | None:
        return (
            self.cost_e4 / PRICE_SCALE / (self.filled_e2 / COUNT_SCALE) if self.filled_e2 else None
        )


def fill(
    asks: pl.DataFrame,
    venue: str,
    side: str,
    seen: float,
    wanted_e2: int,
    arrives: datetime,
    until: datetime,
    won: bool,
    settings: Settings,
) -> Leg:
    """Fill one buy order against later trades in which someone bought the same fighter.

    `asks` holds that fight's trades on the venue. The order pays no more than the price
    seen plus the slippage allowance, and takes each qualifying trade's size once, in
    time order, until it has the contracts it wants.
    """
    limit_e4 = round((seen + settings.slippage) * PRICE_SCALE)
    leg = Leg(venue, side, wanted_e2)
    offered = asks.filter(
        (pl.col("side") == side)
        & (pl.col("ts") > arrives)
        & (pl.col("ts") <= until)
        & (pl.col("price_e4") <= limit_e4)
    ).sort("ts")
    for when, price_e4, size_e2 in offered.select("ts", "price_e4", "size_e2").iter_rows():
        take_e2 = min(size_e2, leg.wanted_e2 - leg.filled_e2)
        if take_e2 <= 0:
            break
        leg = replace(
            leg,
            last_fill=when,
            filled_e2=leg.filled_e2 + take_e2,
            cost_e4=leg.cost_e4 + price_e4 * take_e2 // COUNT_SCALE,
            fee_e4=leg.fee_e4 + taker_fee_e4(venue, price_e4, take_e2, settings),
            payoff_e4=leg.payoff_e4 + (PRICE_SCALE * take_e2 // COUNT_SCALE if won else 0),
        )
    return leg


def _trade(
    signal: Json,
    asks_by_fight: dict[str, dict[Any, pl.DataFrame]],
    empty: pl.DataFrame,
    settings: Settings,
) -> dict[str, Leg]:
    """Both legs of one signal.

    The far leg goes first, for as many whole contracts as the stake buys at the price
    seen. The hedge follows once it has filled, for exactly what filled, so a completed
    pair pays one dollar a contract whoever wins and a missed far leg leaves no hedge
    standing alone.
    """
    latency = timedelta(seconds=settings.latency_s)
    window = timedelta(seconds=settings.fill_window_s)
    round_over = signal["next_start_ts"]

    def send(venue: str, side: str, seen: float, wanted_e2: int, arrives: datetime) -> Leg:
        until = arrives + window if round_over is None else min(arrives + window, round_over)
        won = signal["a_won"] == (side == "a")
        venue_asks = asks_by_fight.get(venue, {}).get(signal["fight_id"], empty)
        return fill(venue_asks, venue, side, seen, wanted_e2, arrives, until, won, settings)

    wanted_e2 = int(settings.stake / max(signal["seen_far"], 0.01)) * COUNT_SCALE
    far = send(
        signal["far_venue"], signal["side"], signal["seen_far"], wanted_e2, signal["ts"] + latency
    )
    hedge_side = "b" if signal["side"] == "a" else "a"
    near = Leg(signal["near_venue"], hedge_side, 0)
    # No hedge without a price for it: the `model` rule may see one venue only.
    if far.last_fill is not None and signal["seen_near"] is not None:
        near = send(
            signal["near_venue"], hedge_side, signal["seen_near"], far.filled_e2,
            far.last_fill + latency,
        )  # fmt: skip
    return {"far": far, "near": near}


def simulate(
    timed: pl.DataFrame,
    prints: dict[str, pl.DataFrame],
    asks: dict[str, pl.DataFrame],
    settings: Settings,
    *,
    model: str = "p_stack",
) -> pl.DataFrame:
    """One row per signal: what was seen, what filled on each leg, and what it paid.

    `timed` needs `a_won` for settlement. The far leg alone is the directional trade;
    far and near together are the hedged pair, whose payoff is one dollar per matched
    contract whoever wins. Whatever part of the far leg the hedge fails to cover stays
    a directional position and is settled with the rest.
    """
    found = signals(scan(timed, prints, settings, model=model), settings).join(
        timed.select(*KEYS, "a_won"), on=KEYS
    )
    by_fight = {
        venue: {
            key[0]: frame
            for key, frame in venue_asks.partition_by("fight_id", as_dict=True).items()
        }
        for venue, venue_asks in asks.items()
    }
    empty = pl.DataFrame(schema=_ASK_SCHEMA)
    rows: list[Json] = []
    for signal in found.iter_rows(named=True):
        legs = _trade(signal, by_fight, empty, settings)
        row: Json = {name: signal[name] for name in found.columns if name != "next_start_ts"}
        for name, leg in legs.items():
            row.update(
                {
                    f"{name}_contracts": leg.filled_e2 / COUNT_SCALE,
                    f"{name}_wanted": leg.wanted_e2 / COUNT_SCALE,
                    f"{name}_price": leg.average_price,
                    f"{name}_cost": leg.cost_e4 / PRICE_SCALE,
                    f"{name}_fee": leg.fee_e4 / PRICE_SCALE,
                    f"{name}_pnl": leg.pnl_e4 / PRICE_SCALE,
                }
            )
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def summarise(
    trades: pl.DataFrame, legs: Sequence[str], *, draws: int = 2000, seed: int = 0
) -> Json:
    """Totals for a strategy made of the given legs ("far", or "far" and "near").

    A signal counts as traded when its far leg filled at all. The interval on profit is
    a 95% bootstrap that resamples fights, and is None with fewer than five of them.
    """
    if trades.height == 0:
        return dict(_NOTHING)
    traded = trades.filter(pl.col("far_contracts") > 0)
    pnl = pl.sum_horizontal([pl.col(f"{leg}_pnl") for leg in legs])
    cost = pl.sum_horizontal([pl.col(f"{leg}_cost") + pl.col(f"{leg}_fee") for leg in legs])
    fees = pl.sum_horizontal([pl.col(f"{leg}_fee") for leg in legs])
    per_trade = traded.select("fight_id", pnl=pnl, cost=cost, fees=fees)
    total_pnl, total_cost = float(per_trade["pnl"].sum()), float(per_trade["cost"].sum())
    low = high = None
    per_fight = per_trade.group_by("fight_id", maintain_order=True).agg(pl.col("pnl").sum())
    if per_fight.height >= 5:
        values = per_fight["pnl"].to_numpy()
        picks = np.random.default_rng(seed).integers(0, len(values), size=(draws, len(values)))
        low, high = (float(q) for q in np.quantile(values[picks].sum(axis=1), [0.025, 0.975]))
    return {
        "signals": trades.height,
        "traded": traded.height,
        "fights": per_fight.height,
        "cost": total_cost,
        "fees": float(per_trade["fees"].sum()),
        "pnl": total_pnl,
        "return_on_cost": total_pnl / total_cost if total_cost else None,
        "winners": int((per_trade["pnl"] > 0).sum()),
        "pnl_low": low,
        "pnl_high": high,
    }
