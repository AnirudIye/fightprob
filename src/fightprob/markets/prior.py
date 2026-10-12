"""Link Kalshi winner markets to fights and read off the pre-fight market probability."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import polars as pl

from fightprob.data.names import char_dice, last_pair_key, pair_key
from fightprob.markets.units import PRICE_SCALE

Json = dict[str, Any]

MAX_DATE_GAP_DAYS = 2
FUZZY_MIN_SCORE = 0.8
FUZZY_MIN_LEAD = 0.1

# Prices count as pre-fight only if they are safely before the first bell. The bell is
# located two ways and the earlier is used: back from the market close (which can lag the
# result by anything from five minutes to hours) and back from the moment the tape shows
# the fight was decided (which a stray late trade can push later).
CLOSE_MARGIN = timedelta(minutes=20)
RESOLVED_MARGIN = timedelta(minutes=15)
WINDOW = timedelta(minutes=60)
DECIDED_PRICE_E4 = 9000


def _pair(row: Json) -> str:
    return f"{row['fighter_a']} {row['fighter_b']}"


def link_kalshi(fights: pl.DataFrame, kalshi_fights: pl.DataFrame) -> pl.DataFrame:
    """Match each Kalshi event to a fight; orient its two tickers to fighter A and B.

    Candidates are fights within two days of the date in the ticker. Three passes, each
    over what the previous one left: identical full names, identical family names, then
    letter overlap of both names (for reordered or respelled names), accepted only when
    it is high and clearly ahead of the next-best candidate.
    """
    by_date: dict[date, list[Json]] = {}
    for fight in fights.select(
        "fight_id", "event_date", "fighter_a", "fighter_b", "pair_key"
    ).iter_rows(named=True):
        by_date.setdefault(fight["event_date"], []).append(fight)

    def candidates(event: Json, taken: set[str]) -> list[Json]:
        days = range(-MAX_DATE_GAP_DAYS, MAX_DATE_GAP_DAYS + 1)
        nearby = [
            fight
            for offset in days
            for fight in by_date.get(event["event_date"] + timedelta(days=offset), [])
        ]
        return [fight for fight in nearby if fight["fight_id"] not in taken]

    def by_full_name(event: Json, pool: list[Json]) -> Json | None:
        key = pair_key(event["fighter_a"], event["fighter_b"])
        hits = [fight for fight in pool if fight["pair_key"] == key]
        return hits[0] if len(hits) == 1 else None

    def by_last_name(event: Json, pool: list[Json]) -> Json | None:
        key = last_pair_key(event["fighter_a"], event["fighter_b"])
        hits = [f for f in pool if last_pair_key(f["fighter_a"], f["fighter_b"]) == key]
        return hits[0] if len(hits) == 1 else None

    def by_letters(event: Json, pool: list[Json]) -> Json | None:
        scored = sorted(((char_dice(_pair(event), _pair(f)), f) for f in pool), key=lambda s: -s[0])
        if not scored or scored[0][0] < FUZZY_MIN_SCORE:
            return None
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        return scored[0][1] if scored[0][0] - runner_up >= FUZZY_MIN_LEAD else None

    events = list(kalshi_fights.iter_rows(named=True))
    taken: set[str] = set()
    matched: dict[str, tuple[Json, str]] = {}
    passes = (("full_name", by_full_name), ("last_name", by_last_name), ("letters", by_letters))
    for label, matcher in passes:
        for event in events:
            if event["event_ticker"] in matched:
                continue
            hit = matcher(event, candidates(event, taken))
            if hit is not None:
                matched[event["event_ticker"]] = (hit, label)
                taken.add(hit["fight_id"])

    rows = []
    for event in events:
        if event["event_ticker"] not in matched:
            continue
        fight, label = matched[event["event_ticker"]]
        # Kalshi orders its two tickers alphabetically; decide which one is fighter A.
        first_is_a = char_dice(event["fighter_a"], fight["fighter_a"]) >= char_dice(
            event["fighter_a"], fight["fighter_b"]
        )
        rows.append(
            {
                "fight_id": fight["fight_id"],
                "event_ticker": event["event_ticker"],
                "close_ts": event["close_ts"],
                "match": label,
                "ticker_a": event["ticker_a"] if first_is_a else event["ticker_b"],
                "ticker_b": event["ticker_b"] if first_is_a else event["ticker_a"],
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "fight_id": pl.String,
            "event_ticker": pl.String,
            "close_ts": pl.Datetime("us", "UTC"),
            "match": pl.String,
            "ticker_a": pl.String,
            "ticker_b": pl.String,
        },
    ).sort("fight_id")


def prefight_prices(
    links: pl.DataFrame, fights: pl.DataFrame, trades: pl.DataFrame
) -> pl.DataFrame:
    """Volume-weighted Kalshi probability that fighter A wins, from before the first bell.

    Also returns `resolved_ts`, the moment the tape shows the fight was decided: the last
    trade of the winner's contract below 90 cents.
    """
    timing = links.join(
        fights.select("fight_id", "outcome", "end_round", "end_time_s"), on="fight_id"
    ).with_columns(
        fight_wall=pl.duration(
            seconds=(pl.col("end_round") - 1) * 360 + pl.col("end_time_s").fill_null(300)
        ),
        winner_ticker=pl.when(pl.col("outcome") == "a")
        .then(pl.col("ticker_a"))
        .when(pl.col("outcome") == "b")
        .then(pl.col("ticker_b")),
    )
    resolved = (
        trades.lazy()
        .join(timing.lazy().select("fight_id", ticker="winner_ticker"), on="ticker")
        .filter(pl.col("yes_price_e4") < DECIDED_PRICE_E4)
        .group_by("fight_id")
        .agg(resolved_ts=pl.col("created_ts").max())
        .collect()
    )
    from_close = pl.col("close_ts") - pl.col("fight_wall") - CLOSE_MARGIN
    from_tape = pl.col("resolved_ts") - pl.col("fight_wall") - RESOLVED_MARGIN
    timing = timing.join(resolved, on="fight_id", how="left").with_columns(
        cutoff_ts=pl.min_horizontal(from_close, from_tape)
    )
    # A trade in fighter B's market at price p is a trade on fighter A at 1 - p.
    sides = pl.concat(
        [
            timing.select("fight_id", "cutoff_ts", ticker="ticker_a", flip=pl.lit(False)),
            timing.select("fight_id", "cutoff_ts", ticker="ticker_b", flip=pl.lit(True)),
        ]
    )
    price_a = (
        pl.when(pl.col("flip"))
        .then(PRICE_SCALE - pl.col("yes_price_e4"))
        .otherwise(pl.col("yes_price_e4"))
        / PRICE_SCALE
    )
    window = (
        trades.lazy()
        .join(sides.lazy(), on="ticker")
        .filter(
            (pl.col("created_ts") <= pl.col("cutoff_ts"))
            & (pl.col("created_ts") > pl.col("cutoff_ts") - WINDOW)
        )
        .with_columns(price_a=price_a)
        .group_by("fight_id")
        .agg(
            kalshi_prior_a=(pl.col("price_a") * pl.col("count_e2")).sum()
            / pl.col("count_e2").sum(),
            kalshi_prior_trades=pl.len(),
        )
        .collect()
    )
    return (
        timing.select(
            "fight_id",
            "event_ticker",
            "ticker_a",
            "ticker_b",
            "match",
            "close_ts",
            "resolved_ts",
            "cutoff_ts",
        )  # fmt: skip
        .join(window, on="fight_id", how="left")
        .with_columns(pl.col("kalshi_prior_trades").fill_null(0))
        .sort("fight_id")
    )
