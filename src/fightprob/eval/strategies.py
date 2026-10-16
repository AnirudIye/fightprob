"""Trading rules tried on the recorded tapes of both venues, on paper.

Every rule produces signals: a fight, a moment, the venue to buy on, the fighter to buy and
the price seen. Each signal is executed like the other paper trades (`outlier.fill`): the
order arrives after a latency and fills only against later trades in which someone else
bought the same fighter at no more than the price seen plus a slippage allowance; taker
fees are paid and the contracts are held to settlement. Each trade is also marked to the
venue's later price, which says whether the price moved its way without the noise of the
result.

Polymarket's trade times are block times, a few seconds after the match. Its prints and
offers can be moved earlier by `shift_s` before anything is computed, so that a lag in its
clock is not mistaken for a lag in its prices.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import polars as pl

from fightprob.eval.outlier import KALSHI, POLYMARKET, Settings, fill
from fightprob.markets.units import COUNT_SCALE, PRICE_SCALE

Json = dict[str, Any]
VENUES = (KALSHI, POLYMARKET)
STALE_S = 60  # a venue whose newest trade is older than this has no price
COOLDOWN_S = 60  # after a signal, the same rule waits this long in that fight


def shift(frame: pl.DataFrame, seconds: float) -> pl.DataFrame:
    """The same prints or offers, `seconds` earlier."""
    return frame.with_columns(pl.col("ts") - timedelta(seconds=seconds))


def fight_windows(round_times: pl.DataFrame, fights: pl.DataFrame) -> pl.DataFrame:
    """Each decided fight's first bell and end, with its result and date."""
    span = round_times.group_by("fight_id").agg(
        bell_ts=pl.col("start_ts").min(), end_ts=pl.max_horizontal("start_ts", "end_ts").max()
    )
    return (
        fights.filter(pl.col("outcome").is_in(["a", "b"]))
        .select("fight_id", "event_date", a_won=pl.col("outcome") == "a")
        .join(span, on="fight_id")
        .drop_nulls(["bell_ts", "end_ts"])
    )


def seconds_grid(prints: pl.DataFrame, windows: pl.DataFrame) -> pl.DataFrame:
    """For every second from each fight's first bell to its end: the newest price on
    fighter A at or before it, and how old that trade is. Seconds with no trade within
    `STALE_S` have no price."""
    grid = (
        windows.join(prints.select("fight_id").unique(), on="fight_id", how="semi")
        .select(
            "fight_id",
            ts=pl.datetime_ranges(pl.col("bell_ts"), pl.col("end_ts"), "1s"),
        )
        .explode("ts", empty_as_null=True)
        .sort("fight_id", "ts")
    )
    tape = (
        prints.join(windows.select("fight_id"), on="fight_id", how="semi")
        .group_by("fight_id", "ts")
        .agg(price=(pl.col("price_a_e4") * pl.col("size_e2")).sum() / pl.col("size_e2").sum() / 1e4)
        .with_columns(pl.col("price").fill_nan(None))
        .drop_nulls("price")
        .with_columns(trade_ts=pl.col("ts"))
        .sort("fight_id", "ts")
    )
    joined = grid.join_asof(
        tape, on="ts", by="fight_id", strategy="backward", check_sortedness=False
    )
    age = (pl.col("ts") - pl.col("trade_ts")).dt.total_seconds()
    return joined.with_columns(price=pl.when(age <= STALE_S).then(pl.col("price")), age_s=age).drop(
        "trade_ts"
    )


def _side_price(price_a: float, side: str) -> float:
    return price_a if side == "a" else 1.0 - price_a


def _cooled(rows: Iterable[Json], cooldown_s: float = COOLDOWN_S) -> list[Json]:
    """Signals in time order, keeping one per fight within each `cooldown_s`."""
    kept: list[Json] = []
    last: dict[str, Any] = {}
    for row in sorted(rows, key=lambda r: (r["fight_id"], r["ts"])):
        before = last.get(row["fight_id"])
        if before is None or (row["ts"] - before).total_seconds() >= cooldown_s:
            kept.append(row)
            last[row["fight_id"]] = row["ts"]
    return kept


def follow_leader(
    grids: dict[str, pl.DataFrame],
    leader: str,
    *,
    move: float,
    window_s: int,
    gap: float,
) -> list[Json]:
    """The leader's price moved by `move` or more over the last `window_s` seconds while
    the lagging venue's newest price still sits at least `gap` behind it: buy, on the
    lagging venue, the fighter the leader moved towards."""
    lagger = POLYMARKET if leader == KALSHI else KALSHI
    lead = grids[leader].select("fight_id", "ts", lead="price")
    past = lead.with_columns(pl.col("ts") + timedelta(seconds=window_s)).rename(
        {"lead": "lead_before"}
    )
    lag = grids[lagger].select("fight_id", "ts", lag="price")
    both = (
        lead.join(past, on=["fight_id", "ts"])
        .join(lag, on=["fight_id", "ts"])
        .drop_nulls()
        .with_columns(
            moved=pl.col("lead") - pl.col("lead_before"), behind=pl.col("lead") - pl.col("lag")
        )
        .filter(
            (pl.col("moved").abs() >= move)
            & (pl.col("behind").abs() >= gap)
            & (pl.col("moved").sign() == pl.col("behind").sign())
        )
    )
    rows = []
    for row in both.iter_rows(named=True):
        side = "a" if row["moved"] > 0 else "b"
        rows.append(
            {
                "fight_id": row["fight_id"],
                "ts": row["ts"],
                "venue": lagger,
                "side": side,
                "seen": _side_price(row["lag"], side),
            }
        )
    return _cooled(rows)


def jumps(
    grid: pl.DataFrame, venue: str, *, jump: float, window_s: int, fade: bool = False
) -> list[Json]:
    """The venue's price moved by `jump` or more over the last `window_s` seconds: buy
    the fighter it moved towards (continuation), or the other one (`fade`)."""
    now = grid.select("fight_id", "ts", "price")
    past = now.with_columns(pl.col("ts") + timedelta(seconds=window_s)).rename({"price": "before"})
    moved = (
        now.join(past, on=["fight_id", "ts"])
        .drop_nulls()
        .with_columns(moved=pl.col("price") - pl.col("before"))
        .filter(pl.col("moved").abs() >= jump)
    )
    rows = []
    for row in moved.iter_rows(named=True):
        towards = "a" if row["moved"] > 0 else "b"
        side = ("b" if towards == "a" else "a") if fade else towards
        rows.append(
            {
                "fight_id": row["fight_id"],
                "ts": row["ts"],
                "venue": venue,
                "side": side,
                "seen": _side_price(row["price"], side),
            }
        )
    return _cooled(rows)


def event_moments(actions: pl.DataFrame, round_times: pl.DataFrame) -> pl.DataFrame:
    """Wall-clock moment of each logged action: its round's logged start plus the clock
    time gone. Stoppages inside the round would make it a little later; they are ignored."""
    starts = round_times.select("fight_id", "round", "start_ts")
    return (
        actions.drop_nulls(["side", "elapsed_s"])
        .join(starts, on=["fight_id", "round"])
        .with_columns(ts=pl.col("start_ts") + pl.duration(seconds=pl.col("elapsed_s")))
        .select("fight_id", "type", "side", "ts")
    )


def after_events(
    moments: pl.DataFrame, grid: pl.DataFrame, venue: str, *, kind: str, delay_s: int
) -> list[Json]:
    """`delay_s` after each logged action of `kind`, buy the fighter who did it at the
    venue's price then."""
    wanted = (
        moments.filter(pl.col("type") == kind)
        .with_columns(pl.col("ts").dt.truncate("1s") + timedelta(seconds=delay_s))
        .sort("fight_id", "ts")
    )
    priced = wanted.join(grid.select("fight_id", "ts", "price"), on=["fight_id", "ts"]).drop_nulls(
        "price"
    )
    rows = [
        {
            "fight_id": row["fight_id"],
            "ts": row["ts"],
            "venue": venue,
            "side": row["side"],
            "seen": _side_price(row["price"], row["side"]),
        }
        for row in priced.iter_rows(named=True)
    ]
    return _cooled(rows, cooldown_s=1)


def at_breaks(
    timed: pl.DataFrame, venue: str, column: str, *, low: float, high: float
) -> list[Json]:
    """At each round break, buy whichever fighter the venue prices between `low` and
    `high`: the favourite with (0.8, 0.97), a long shot with (0.03, 0.2)."""
    rows = []
    for row in timed.drop_nulls(column).iter_rows(named=True):
        for side in ("a", "b"):
            price = _side_price(row[column], side)
            if low <= price <= high:
                rows.append(
                    {
                        "fight_id": row["fight_id"],
                        "ts": row["ts"],
                        "venue": venue,
                        "side": side,
                        "seen": price,
                    }
                )
    return rows


@dataclass(frozen=True)
class Execution:
    latency_s: float = 2.0
    fill_window_s: float = 20.0
    slippage: float = 0.02
    stake: float = 100.0
    markouts_s: tuple[int, ...] = (60, 300)


def execute(
    signals: list[Json],
    asks: dict[str, pl.DataFrame],
    grids: dict[str, pl.DataFrame],
    windows: pl.DataFrame,
    execution: Execution | None = None,
) -> pl.DataFrame:
    """Fill each signal, settle it, and mark it to the venue's price later on.

    `markout_<s>` is, per contract, the venue's price for the fighter bought `s` seconds
    after the fill minus the average price paid and the fee: what selling then at that
    price would have made, before the fee to sell.
    """
    chosen = execution or Execution()
    settings = Settings(
        latency_s=chosen.latency_s,
        fill_window_s=chosen.fill_window_s,
        slippage=chosen.slippage,
        stake=chosen.stake,
    )
    if not signals:
        return pl.DataFrame()
    won = dict(windows.select("fight_id", "a_won").iter_rows())
    dates = dict(windows.select("fight_id", "event_date").iter_rows())
    by_fight = {
        venue: {key[0]: part for key, part in frame.partition_by("fight_id", as_dict=True).items()}
        for venue, frame in asks.items()
    }
    prices = {
        venue: {key[0]: part for key, part in grid.partition_by("fight_id", as_dict=True).items()}
        for venue, grid in grids.items()
    }
    rows = []
    for signal in signals:
        fight = signal["fight_id"]
        if fight not in won or not 0.01 <= signal["seen"] <= 0.99:
            continue
        arrives = signal["ts"] + timedelta(seconds=chosen.latency_s)
        until = arrives + timedelta(seconds=chosen.fill_window_s)
        wanted_e2 = int(chosen.stake / signal["seen"] * COUNT_SCALE)
        offers = by_fight[signal["venue"]].get(fight)
        if offers is None or wanted_e2 <= 0:
            continue
        leg = fill(
            offers,
            signal["venue"],
            signal["side"],
            signal["seen"],
            wanted_e2,
            arrives,
            until,
            won[fight] == (signal["side"] == "a"),
            settings,
        )
        if leg.filled_e2 == 0:
            continue
        contracts = leg.filled_e2 / COUNT_SCALE
        paid = leg.cost_e4 / PRICE_SCALE / contracts
        fee = leg.fee_e4 / PRICE_SCALE / contracts
        row: Json = {
            **signal,
            "event_date": dates[fight],
            "contracts": contracts,
            "paid": paid,
            "cost": (leg.cost_e4 + leg.fee_e4) / PRICE_SCALE,
            "pnl": leg.pnl_e4 / PRICE_SCALE,
        }
        grid = prices[signal["venue"]].get(fight)
        for horizon in chosen.markouts_s:
            later = None
            if grid is not None and leg.last_fill is not None:
                moment = leg.last_fill + timedelta(seconds=horizon)
                found = grid.filter(pl.col("ts") <= moment).tail(1)
                if found.height and found["price"][0] is not None:
                    later = _side_price(found["price"][0], signal["side"])
            row[f"markout_{horizon}"] = None if later is None else later - paid - fee
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def summary(placed: pl.DataFrame, *, draws: int = 2000, seed: int = 0) -> Json:
    """Bets, fights, profit and return with a fight-clustered 95% interval, and the mean
    markout per contract with its interval."""
    from fightprob.eval.patterns import result

    if placed.height == 0:
        return {"bets": 0, "fights": 0, "cost": 0.0, "pnl": 0.0, "return": None, "low": None,
                "high": None}  # fmt: skip
    out: Json = result(placed, draws=draws, seed=seed)
    rng = np.random.default_rng(seed)
    for column in [name for name in placed.columns if name.startswith("markout_")]:
        part = placed.drop_nulls(column)
        if part.height == 0:
            out[column] = None
            continue
        per_fight = part.group_by("fight_id").agg(
            total=(pl.col(column) * pl.col("contracts")).sum(), contracts=pl.col("contracts").sum()
        )
        total, count = per_fight["total"].to_numpy(), per_fight["contracts"].to_numpy()
        out[column] = float(total.sum() / count.sum())
        if per_fight.height >= 10:
            picks = rng.integers(0, len(total), size=(draws, len(total)))
            means = total[picks].sum(axis=1) / count[picks].sum(axis=1)
            out[f"{column}_low"], out[f"{column}_high"] = (
                float(q) for q in np.quantile(means, [0.025, 0.975])
            )
    return out


def lead_lag(
    grids: dict[str, pl.DataFrame], lags_s: Iterable[int], step_s: int = 5
) -> pl.DataFrame:
    """How Kalshi's price changes line up with Polymarket's at each lag.

    Changes are taken over `step_s` seconds at seconds where both venues have a price.
    At a positive lag, Kalshi's change is set against Polymarket's change that many
    seconds later: a peak there means Kalshi moves first.
    """
    both = (
        grids[KALSHI]
        .select("fight_id", "ts", kalshi="price")
        .join(grids[POLYMARKET].select("fight_id", "ts", polymarket="price"), on=["fight_id", "ts"])
        .sort("fight_id", "ts")
        .with_columns(
            d_kalshi=pl.col("kalshi") - pl.col("kalshi").shift(step_s).over("fight_id"),
            d_polymarket=pl.col("polymarket") - pl.col("polymarket").shift(step_s).over("fight_id"),
        )
    )
    rows = []
    for lag in lags_s:
        paired = both.with_columns(
            later=pl.col("d_polymarket").shift(-lag).over("fight_id")
        ).drop_nulls(["d_kalshi", "later"])
        paired = paired.filter((pl.col("d_kalshi") != 0) | (pl.col("later") != 0))
        rows.append(
            {
                "lag_s": lag,
                "pairs": paired.height,
                "correlation": float(np.corrcoef(paired["d_kalshi"], paired["later"])[0, 1])
                if paired.height > 2
                else float("nan"),
            }
        )
    return pl.DataFrame(rows)


def rule_grid(
    grids: dict[str, pl.DataFrame],
    moments: pl.DataFrame,
    timed: pl.DataFrame,
    columns: dict[str, str],
) -> dict[str, list[Json]]:
    """Every rule at every setting tried, by name. The settings were fixed before any
    result was read. `timed` has the round-break checkpoints with each venue's price in
    `columns[venue]` and the moment of that price in `ts`."""
    rules: dict[str, list[Json]] = {}
    for leader in VENUES:
        for move in (0.05, 0.10, 0.15):
            for window in (10, 30):
                for gap in (0.05, 0.10):
                    rules[f"follow {leader} move {move} in {window}s gap {gap}"] = follow_leader(
                        grids, leader, move=move, window_s=window, gap=gap
                    )
    for venue in VENUES:
        for jump in (0.10, 0.20, 0.30):
            for window in (10, 30, 60):
                rules[f"continue {venue} jump {jump} in {window}s"] = jumps(
                    grids[venue], venue, jump=jump, window_s=window
                )
                rules[f"fade {venue} jump {jump} in {window}s"] = jumps(
                    grids[venue], venue, jump=jump, window_s=window, fade=True
                )
        for kind in ("knockdown", "takedown", "submission_attempt", "reversal"):
            for delay in (5, 15, 30, 60):
                rules[f"after {kind} {venue} +{delay}s"] = after_events(
                    moments, grids[venue], venue, kind=kind, delay_s=delay
                )
        for low, high, label in (
            (0.80, 0.97, "favourite 80-97"),
            (0.90, 0.97, "favourite 90-97"),
            (0.03, 0.20, "longshot 3-20"),
            (0.03, 0.10, "longshot 3-10"),
        ):
            rules[f"{label} {venue} at break"] = at_breaks(
                timed, venue, columns[venue], low=low, high=high
            )
    return rules


def family(rule: str) -> str:
    """The rule without its settings: `follow kalshi`, `after knockdown kalshi`, ..."""
    words = rule.split()
    if words[0] in ("follow", "continue", "fade"):
        return " ".join(words[:2])
    return " ".join(words[:3])


def pick(results: pl.DataFrame, *, min_bets: int = 30, min_fights: int = 15) -> pl.DataFrame:
    """For each family, the setting with the best return on the earlier fights (among
    those with enough bets there), beside its result on the later fights.

    `results` has one row per rule and part ("earlier" or "later") with the columns of
    `summary`. Settings are never chosen on the later fights.
    """
    earlier = results.filter(pl.col("part") == "earlier").drop("part")
    later = results.filter(pl.col("part") == "later").drop("part")
    both = earlier.join(later, on="rule", how="left", suffix="_later").with_columns(
        family=pl.col("rule").map_elements(family, return_dtype=pl.String)
    )
    return (
        both.filter((pl.col("bets") >= min_bets) & (pl.col("fights") >= min_fights))
        .sort("return", descending=True)
        .group_by("family", maintain_order=True)
        .first()
        .sort("family")
    )
