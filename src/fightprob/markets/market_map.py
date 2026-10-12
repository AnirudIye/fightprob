"""Turn Kalshi event and market rows into one row per fight."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

import polars as pl

_EVENT_TICKER = re.compile(
    r"^(?P<series>[A-Z0-9]+)-(?P<yy>\d{2})(?P<mon>[A-Z]{3})(?P<dd>\d{2})(?P<code>[A-Z0-9]+)$"
)


@dataclass(frozen=True)
class EventKey:
    series: str
    event_date: date  # the date the fight was originally scheduled for
    code: str


def parse_event_ticker(ticker: str) -> EventKey:
    """Split a ticker such as KXUFCFIGHT-26OCT10ALLDUN into series, date and fight code."""
    match = _EVENT_TICKER.match(ticker)
    if match is None:
        raise ValueError(f"unrecognised event ticker {ticker!r}")
    day = datetime.strptime(f"{match['yy']}{match['mon']}{match['dd']}", "%y%b%d").date()
    return EventKey(series=match["series"], event_date=day, code=match["code"])


def fights_frame(events: pl.DataFrame, markets: pl.DataFrame) -> pl.DataFrame:
    """One row per two-sided winner event, with both fighters and the settled winner."""
    per_event = (
        markets.sort("ticker")
        .group_by("event_ticker", maintain_order=True)
        .agg(
            market_count=pl.len(),
            ticker_a=pl.col("ticker").first(),
            ticker_b=pl.col("ticker").last(),
            fighter_a=pl.col("yes_sub_title").first(),
            fighter_b=pl.col("yes_sub_title").last(),
            winner=pl.col("yes_sub_title").filter(pl.col("result") == "yes").first(),
            settled=(pl.col("status") == "finalized").all(),
            close_ts=pl.col("close_ts").max(),
            volume_e2=pl.col("volume_e2").sum(),
        )
        .filter(pl.col("market_count") == 2)
        .drop("market_count")
    )
    dates = [parse_event_ticker(t).event_date for t in per_event["event_ticker"]]
    return (
        per_event.with_columns(event_date=pl.Series(dates, dtype=pl.Date))
        .join(events.select("event_ticker", "title"), on="event_ticker", how="left")
        .sort("event_date", "event_ticker")
    )
