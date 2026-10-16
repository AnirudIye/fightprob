"""How late UFC's live feed posted each tracking-log entry, and what Kalshi did meanwhile.

Reads a `fightprob feed watch` recording. An entry's clock moment is its round's logged
start, plus the fight-clock time gone (`RoundTime` counts down from the time the round
started with), plus the stoppages logged earlier in that round. Its posting delay is the
first read that showed it minus that moment; the read before gives a lower bound. An
entry already in the log when a run started has no delay, and one first read after a
gap in reading (`poll_gap_s`) is kept out of the summary.

The read times are this machine's clock and the moments are UFC's, so the report also
compares the machine's clock with the `Date` and `Age` headers CloudFront sent, which
are whole seconds: good to about a second, enough to catch a clock that is far off.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from statistics import median
from typing import Any

import polars as pl

from fightprob.data.build import WINNER_SERIES
from fightprob.feed.watch import CHANGES, LATEST, POLLS, card_starts, read_jsonl
from fightprob.markets.inplay import kalshi_prints, price_from_prints
from fightprob.markets.market_map import fights_frame, parse_event_ticker
from fightprob.markets.matching import match_fights, same_fighter
from fightprob.markets.tape import EVENT_SCHEMA, MARKET_SCHEMA, TRADE_SCHEMA

Json = dict[str, Any]
TS = pl.Datetime("us", "UTC")

ROUND_S = 300  # when a round's start does not say how long the clock was set for
FAST_S = 15  # the knockdown edge needs the news within about this (HANDOFF section 25)
MAX_GAP_S = 10.0  # entries first read after a longer gap in reading are left out of the summary
# The scorer's price at these offsets from the knockdown's clock moment, as in the backtest
# (bought at +5 s, marked at +65 s), and from when the feed first showed it.
CLOCK_OFFSETS = (-30, 0, 5, 15, 30, 65, 120)
SEEN_OFFSETS = (0, 60)
# The newest trade counts as the price for this long; trades in the last second are averaged.
STALE = timedelta(seconds=60)
LAST_SECOND = timedelta(seconds=1)

DELAY_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "fight_id": pl.Int64,
    "key": pl.String,
    "action_id": pl.Int64,
    "type": pl.String,
    "fighter_id": pl.Int64,
    "round": pl.Int32,
    "round_time": pl.String,
    "elapsed_s": pl.Int32,
    "paused_s": pl.Float64,
    "clock_ts": TS,
    "stamp_ts": TS,
    "seen_ts": TS,
    "previous_poll_ts": TS,
    "poll_gap_s": pl.Float64,
    "delay_s": pl.Float64,
    "delay_low_s": pl.Float64,
    "stamp_delay_s": pl.Float64,
}


def _clock_s(value: str | None) -> int | None:
    match = re.fullmatch(r"(\d+):(\d\d)", value or "")
    return int(match[1]) * 60 + int(match[2]) if match else None


def _ts(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _seconds(later: datetime | None, earlier: datetime | None) -> float | None:
    return (later - earlier).total_seconds() if later and earlier else None


def _stoppages(rows: list[Json], length: int) -> list[tuple[int, float]]:
    """(clock seconds gone when the round was paused, seconds it stayed paused), pairing
    each pause with the unpause after it. A pause never lifted is left out."""
    stops: list[tuple[int, float]] = []
    paused: Json | None = None
    for row in sorted(rows, key=lambda r: str(r["timestamp"])):  # ISO times, one format
        if row["type"] == "round_pause":
            paused = paused or row
        elif paused is not None:
            left = _clock_s(paused["round_time"])
            stopped = _seconds(_ts(row["timestamp"]), _ts(paused["timestamp"]))
            if left is not None and stopped is not None:
                stops.append((length - left, stopped))
            paused = None
    return stops


def posting_delays(changes: list[Json]) -> pl.DataFrame:
    """One row per entry still in the log that has a round and a clock time: its clock
    moment, when it was first read as its present type, and the posting delay."""
    latest: dict[tuple[int, str], Json] = {}
    first: dict[tuple[int, str, str], Json] = {}
    for row in changes:  # in the order they were read
        entry = (row["fight_id"], row["key"])
        if row["change"] == "removed":
            latest.pop(entry, None)
            continue
        latest[entry] = row
        first.setdefault((*entry, row["type"]), row)

    starts: dict[tuple[int, int], tuple[datetime, int]] = {}
    pauses: dict[tuple[int, int], list[Json]] = {}
    for row in latest.values():
        where, stamp = (row["fight_id"], row["round"]), _ts(row["timestamp"])
        if row["type"] == "round_start" and stamp is not None:
            length = _clock_s(row["round_time"]) or ROUND_S
            if where not in starts or stamp < starts[where][0]:  # a restart keeps the first
                starts[where] = (stamp, length)
        elif row["type"] in ("round_pause", "round_unpause") and stamp is not None:
            pauses.setdefault(where, []).append(row)

    rows = []
    for (fight_id, key), row in latest.items():
        left = _clock_s(row["round_time"])
        # An unpause happens on a stopped clock, so the clock cannot place it.
        if not row["round"] or left is None or row["type"] == "round_unpause":
            continue
        elapsed = paused = clock_ts = None
        if (fight_id, row["round"]) in starts:
            start_ts, length = starts[(fight_id, row["round"])]
            stops = _stoppages(pauses.get((fight_id, row["round"]), []), length)
            elapsed = length - left
            paused = sum(seconds for at, seconds in stops if at < elapsed)
            clock_ts = start_ts + timedelta(seconds=elapsed + paused)
        seen = first[(fight_id, key, row["type"])]
        seen_ts, previous = _ts(seen["seen_ts"]), _ts(seen["previous_poll_ts"])
        stamp_ts = _ts(row["timestamp"])
        known = previous is not None  # otherwise it was already there at the first read
        rows.append(
            {
                "fight_id": fight_id,
                "key": key,
                "action_id": row["action_id"],
                "type": row["type"],
                "fighter_id": row["fighter_id"],
                "round": row["round"],
                "round_time": row["round_time"],
                "elapsed_s": elapsed,
                "paused_s": paused,
                "clock_ts": clock_ts,
                "stamp_ts": stamp_ts,
                "seen_ts": seen_ts,
                "previous_poll_ts": previous,
                "poll_gap_s": _seconds(seen_ts, previous),
                "delay_s": _seconds(seen_ts, clock_ts) if known else None,
                "delay_low_s": _seconds(previous, clock_ts),
                "stamp_delay_s": _seconds(seen_ts, stamp_ts) if known else None,
            }
        )
    return pl.DataFrame(rows, schema=DELAY_SCHEMA).sort("fight_id", "round", "elapsed_s")


def summarise(delays: pl.DataFrame, max_gap_s: float = MAX_GAP_S) -> pl.DataFrame:
    """Posting delay by entry type, over entries read within `max_gap_s` of the read
    before. `within_fast` is the share known within `FAST_S` seconds of the clock."""
    timed = delays.drop_nulls("delay_s").filter(pl.col("poll_gap_s") <= max_gap_s)
    return (
        timed.group_by("type")
        .agg(
            entries=pl.len(),
            median_s=pl.col("delay_s").median(),
            p90_s=pl.col("delay_s").quantile(0.9),
            max_s=pl.col("delay_s").max(),
            within_fast=(pl.col("delay_s") <= FAST_S).mean(),
            stamp_median_s=pl.col("stamp_delay_s").median(),
        )
        .sort("entries", "type", descending=[True, False])
    )


def reads(polls: list[Json]) -> Json:
    """How steadily the feed was read, and this machine's clock against CloudFront's."""
    done = [p for p in polls if p["error"] is None]
    times = [_ts(p["received_ts"]) for p in done]
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:], strict=False) if a and b]
    ahead = []
    for poll in done:
        headers = poll.get("headers") or {}
        received = _ts(poll["received_ts"])
        if not headers.get("date") or received is None:
            continue
        age = headers.get("age", "")
        served = parsedate_to_datetime(headers["date"]) + timedelta(
            seconds=int(age) if age.isdigit() else 0
        )
        # The header is truncated to the second, so an exact clock reads 0.5 s on average.
        ahead.append((received - served).total_seconds() - 0.5)
    return {
        "reads": len(polls),
        "failed": len(polls) - len(done),
        "median_gap_s": median(gaps) if gaps else None,
        "max_gap_s": max(gaps) if gaps else None,
        "clock_ahead_s": median(ahead) if ahead else None,
    }


def _name(fighter: Json) -> str:
    name = fighter.get("Name") or {}
    return " ".join(part for part in (name.get("FirstName"), name.get("LastName")) if part)


def corners(event: Json) -> dict[int, Json]:
    """Each fight's red and blue corner: fighter ids and names."""
    card = {}
    for fight in event.get("FightCard") or []:
        sides = {fighter.get("Corner"): fighter for fighter in fight.get("Fighters") or []}
        if "Red" in sides and "Blue" in sides:
            card[fight["FightId"]] = {
                "red_id": sides["Red"].get("FighterId"),
                "blue_id": sides["Blue"].get("FighterId"),
                "red_name": _name(sides["Red"]),
                "blue_name": _name(sides["Blue"]),
            }
    return card


LINK_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "fight_id": pl.Int64,
    "event_ticker": pl.String,
    "match": pl.String,
    "ticker_a": pl.String,
    "ticker_b": pl.String,
}


def _ticker_date(ticker: str) -> date | None:
    try:
        return parse_event_ticker(ticker).event_date
    except ValueError:
        return None


def link_kalshi(event: Json, kalshi_dir: Path, series: str = WINNER_SERIES) -> pl.DataFrame:
    """The card's fights matched by name to Kalshi winner markets on disk (`kalshi
    backfill`): `ticker_a` is the red corner's market and `ticker_b` the blue's."""
    folder = kalshi_dir / "markets" / series
    starts = card_starts(event)
    card = corners(event)
    if not folder.is_dir() or not starts or not card:
        return pl.DataFrame(schema=LINK_SCHEMA)
    day = min(starts).date()
    paths = [
        path
        for path in sorted(folder.glob("*.parquet"))
        if (listed := _ticker_date(path.stem)) is not None and abs((listed - day).days) <= 2
    ]
    markets = pl.concat(
        [pl.DataFrame(schema=MARKET_SCHEMA), *(pl.read_parquet(path) for path in paths)]
    )
    events_path = kalshi_dir / "events" / f"{series}.parquet"
    events = (
        pl.read_parquet(events_path) if events_path.exists() else pl.DataFrame(schema=EVENT_SCHEMA)
    )
    seekers = [
        {"fight_id": str(fight_id), "fighter_a": names["red_name"],
         "fighter_b": names["blue_name"], "event_date": day}
        for fight_id, names in card.items()
    ]  # fmt: skip
    matched = match_fights(
        seekers,
        fights_frame(events, markets).to_dicts(),
        seeker_id="fight_id",
        pool_id="event_ticker",
    )
    rows = []
    for fight_id, (listing, how) in matched.items():
        names = card[int(fight_id)]
        red_first = same_fighter(listing["fighter_a"], names["red_name"], names["blue_name"])
        red, blue = (
            (listing["ticker_a"], listing["ticker_b"])
            if red_first
            else (listing["ticker_b"], listing["ticker_a"])
        )
        rows.append({"fight_id": int(fight_id), "event_ticker": listing["event_ticker"],
                     "match": how, "ticker_a": red, "ticker_b": blue})  # fmt: skip
    return pl.DataFrame(rows, schema=LINK_SCHEMA).sort("fight_id")


def load_linked_trades(
    links: pl.DataFrame, kalshi_dir: Path, series: str = WINNER_SERIES
) -> pl.DataFrame:
    paths = [
        kalshi_dir / "trades" / series / f"{ticker}.parquet" for ticker in links["event_ticker"]
    ]
    return pl.concat(
        [pl.DataFrame(schema=TRADE_SCHEMA), *(pl.read_parquet(p) for p in paths if p.exists())]
    )


def knockdown_prices(
    delays: pl.DataFrame, event: Json, links: pl.DataFrame, trades: pl.DataFrame
) -> pl.DataFrame:
    """Kalshi's price of the knockdown scorer winning, `CLOCK_OFFSETS` seconds from each
    knockdown's clock moment and `SEEN_OFFSETS` from its first read: the newest trade at
    or before the moment over both of the fight's markets (the last second's averaged by
    size), or none if it is more than `STALE` old."""
    card = corners(event)
    moments = []
    for knockdown in delays.filter(pl.col("type") == "knockdown").iter_rows(named=True):
        names = card.get(knockdown["fight_id"])
        if not names or knockdown["fighter_id"] not in (names["red_id"], names["blue_id"]):
            continue
        anchors = (("clock", knockdown["clock_ts"], CLOCK_OFFSETS),
                   ("seen", knockdown["seen_ts"], SEEN_OFFSETS))  # fmt: skip
        for anchor, moment, offsets in anchors:
            if moment is None:
                continue
            for offset in offsets:
                moments.append(
                    {
                        "fight_id": knockdown["fight_id"],
                        "key": knockdown["key"],
                        "scorer_is_red": knockdown["fighter_id"] == names["red_id"],
                        "anchor": anchor,
                        "offset_s": offset,
                        "ts": moment + timedelta(seconds=offset),
                    }
                )
    frame = pl.DataFrame(
        moments,
        schema={"fight_id": pl.Int64, "key": pl.String, "scorer_is_red": pl.Boolean,
                "anchor": pl.String, "offset_s": pl.Int32, "ts": TS},
    )  # fmt: skip
    priced = price_from_prints(
        kalshi_prints(links, trades), frame, window=LAST_SECOND, max_staleness=STALE
    )
    red = pl.col("p_market")
    return priced.select(
        "fight_id",
        "key",
        "anchor",
        "offset_s",
        "ts",
        price=pl.when(pl.col("scorer_is_red")).then(red).otherwise(1 - red),
        price_age_s="price_age_s",
    )


def knockdown_table(delays: pl.DataFrame, prices: pl.DataFrame) -> pl.DataFrame:
    """One row per knockdown: its posting delay, the scorer's price at each offset, and
    the gain a minute after buying at +5 s on the clock (the backtest) and on first read."""
    label = pl.format(
        "{}{}",
        "anchor",
        pl.when(pl.col("offset_s") >= 0)
        .then(pl.format("+{}", "offset_s"))
        .otherwise(pl.col("offset_s").cast(pl.String)),
    )
    knockdowns = delays.filter(pl.col("type") == "knockdown").select(
        "fight_id", "key", "fighter_id", "round", "round_time", "delay_s", "poll_gap_s"
    )
    if prices.is_empty():
        return knockdowns
    wide = prices.with_columns(label=label).pivot(
        on="label", index=["fight_id", "key"], values="price"
    )
    table = knockdowns.join(wide, on=["fight_id", "key"], how="left")
    gains = {
        "backtest_gain": ("clock+65", "clock+5"),
        "live_gain": ("seen+60", "seen+0"),
    }
    return table.with_columns(
        [
            (pl.col(later) - pl.col(sooner)).alias(name)
            for name, (later, sooner) in gains.items()
            if later in table.columns and sooner in table.columns
        ]
    )


def report(folder: Path, kalshi_dir: Path) -> dict[str, Any]:
    """Everything the report prints, from a recording folder and the Kalshi tape on disk."""
    latest = folder / LATEST
    event: Json = json.loads(latest.read_text(encoding="utf-8")) if latest.exists() else {}
    delays = posting_delays(read_jsonl(folder / CHANGES))
    links = link_kalshi(event, kalshi_dir)
    prices = knockdown_prices(delays, event, links, load_linked_trades(links, kalshi_dir))
    return {
        "event": event,
        "reads": reads(read_jsonl(folder / POLLS)),
        "delays": delays,
        "summary": summarise(delays),
        "links": links,
        "prices": prices,
        "knockdowns": knockdown_table(delays, prices),
    }
