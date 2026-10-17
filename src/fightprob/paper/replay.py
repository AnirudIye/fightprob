"""Rehearse `paper live` on a past card from saved data.

The recorder's log is made up from the saved event: every tracking entry appears
`posting_delay` after its timestamp. The fight's page shows only the rounds whose end has
been logged, with the result taken off. Kalshi has no saved order books for the prop markets,
so a book is made from the trade tape: the purchases in the rest of the break (the next
30 s) stand as the asks; a longer window would let in trades made after a fight was over. The
trader itself is the one `paper live` runs, on a clock that steps a second at a time.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.markets.market_map import parse_event_ticker
from fightprob.markets.units import COUNT_SCALE, PRICE_SCALE

Json = dict[str, Any]

LATENCY = timedelta(seconds=2)
BOOK_WINDOW = timedelta(seconds=30)


@dataclass
class Clock:
    now: datetime

    def __call__(self) -> datetime:
        return self.now


def load_gz(path: Path) -> Json:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload: Json = json.load(handle)
    return payload


def tracking_times(event: Json) -> list[datetime]:
    return [
        datetime.fromisoformat(action["Timestamp"])
        for fight in event.get("FightCard") or []
        for action in fight.get("FightNightTracking") or []
        if action.get("Timestamp")
    ]


def write_recording(
    event: Json, folder: Path, posting_delay: timedelta
) -> tuple[datetime, datetime]:
    """A recorder's folder for a finished event, as if read live; returns the first and
    last moment an entry appears."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for fight in event.get("FightCard") or []:
        for action in fight.get("FightNightTracking") or []:
            if not action.get("Timestamp"):
                continue
            seen = datetime.fromisoformat(action["Timestamp"]) + posting_delay
            rows.append(
                {"seen_ts": seen.isoformat(), "change": "added", "fight_id": fight["FightId"],
                 "key": str(action.get("ActionId")), "type": action.get("Type"),
                 "round": action.get("RoundNumber"), "timestamp": action["Timestamp"],
                 "action": action}
            )  # fmt: skip
    rows.sort(key=lambda row: row["seen_ts"])
    first = datetime.fromisoformat(rows[0]["seen_ts"])
    last = datetime.fromisoformat(rows[-1]["seen_ts"])
    with (folder / "changes.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    polls = [
        {"received_ts": (first - timedelta(minutes=1)).isoformat(), "event_status": "Live"},
        {"received_ts": (last + timedelta(minutes=1)).isoformat(), "event_status": "Final"},
    ]
    (folder / "polls.jsonl").write_text("".join(json.dumps(p) + "\n" for p in polls))
    (folder / "event.json").write_text(json.dumps(event))
    return first, last


def fight_pages(event: Json, fights_dir: Path, clock: Clock) -> Callable[[int], Json | None]:
    """A fight's saved page as it stood at the clock's time: the statistics of rounds whose
    end was logged by then, and no result."""
    ends: dict[int, dict[int, datetime]] = {}
    for fight in event.get("FightCard") or []:
        for action in fight.get("FightNightTracking") or []:
            if action.get("Type") == "round_end" and action.get("RoundNumber"):
                moment = datetime.fromisoformat(action["Timestamp"])
                ends.setdefault(int(fight["FightId"]), {})[int(action["RoundNumber"])] = moment

    def page(live_fight_id: int) -> Json | None:
        path = fights_dir / f"{live_fight_id}.json.gz"
        if not path.exists():
            return None
        saved = load_gz(path)
        shown = {r for r, moment in ends.get(live_fight_id, {}).items() if moment <= clock()}
        stats = [
            {
                **fighter,
                "Rounds": [e for e in fighter.get("Rounds") or [] if e.get("RoundNumber") in shown],
            }
            for fighter in saved.get("RoundStats") or []
        ]
        return {**saved, "Status": "Live", "Result": {}, "RoundStats": stats}

    return page


def tape_books(trades: pl.DataFrame, clock: Clock) -> Callable[[str], Json]:
    """A market's book made from the purchases of the next 30 s (after a two-second delay
    for the order to arrive), in Kalshi's shape: a yes purchase at p stands as a no bid
    at 1 - p, a no purchase as a yes bid at the yes price."""
    by_ticker = {key[0]: part for key, part in trades.partition_by("ticker", as_dict=True).items()}

    def book(ticker: str) -> Json:
        start = clock() + LATENCY
        part = by_ticker.get(ticker)
        levels: dict[str, dict[int, int]] = {"yes_dollars": {}, "no_dollars": {}}
        if part is not None:
            window = part.filter(
                (pl.col("created_ts") > start) & (pl.col("created_ts") <= start + BOOK_WINDOW)
            )
            for row in window.iter_rows(named=True):
                bought_yes = row["taker_book_side"] == "bid"
                side = "no_dollars" if bought_yes else "yes_dollars"
                bid = PRICE_SCALE - row["yes_price_e4"] if bought_yes else row["yes_price_e4"]
                levels[side][bid] = levels[side].get(bid, 0) + row["count_e2"]
        return {
            "orderbook_fp": {
                side: [
                    [f"{p / PRICE_SCALE:.4f}", f"{n / COUNT_SCALE:.2f}"]
                    for p, n in sorted(found.items())
                ]
                for side, found in levels.items()
            }
        }

    return book


def tape_trades(trades: pl.DataFrame) -> Callable[[list[str], datetime, datetime], pl.DataFrame]:
    def window(tickers: list[str], start: datetime, end: datetime) -> pl.DataFrame:
        return trades.filter(
            pl.col("ticker").is_in(tickers)
            & (pl.col("created_ts") > start)
            & (pl.col("created_ts") <= end)
        )

    return window


def winner_listings(markets: pl.DataFrame) -> pl.DataFrame:
    """Winner events with one market per fighter, in the shape `prior.link_kalshi` reads."""
    rows = []
    for (event_ticker,), part in markets.sort("ticker").group_by(
        "event_ticker", maintain_order=True
    ):
        if part.height != 2:
            continue
        first, second = part.iter_rows(named=True)
        rows.append(
            {
                "event_ticker": event_ticker,
                "event_date": parse_event_ticker(str(event_ticker)).event_date,
                "fighter_a": first["yes_sub_title"],
                "fighter_b": second["yes_sub_title"],
                "ticker_a": first["ticker"],
                "ticker_b": second["ticker"],
                "close_ts": first["close_ts"],
            }
        )
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
              "event_ticker": pl.String, "event_date": pl.Date, "fighter_a": pl.String,
              "fighter_b": pl.String, "ticker_a": pl.String, "ticker_b": pl.String,
              "close_ts": pl.Datetime("us", "UTC")}  # fmt: skip
    return pl.DataFrame(rows, schema=schema)
