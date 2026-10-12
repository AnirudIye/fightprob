"""Backfill Kalshi's public trade tape to Parquet, one file per event.

Layout under the output directory:

    events/{series}.parquet
    markets/{series}/{event_ticker}.parquet
    trades/{series}/{event_ticker}.parquet
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.markets.kalshi import KalshiPublic
from fightprob.markets.units import count_e2, price_e4

Json = dict[str, Any]

_TS = pl.Datetime("us", "UTC")

TRADE_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "trade_id": pl.String,
    "ticker": pl.String,
    "created_ts": _TS,
    "yes_price_e4": pl.Int32,
    "count_e2": pl.Int64,
    # Direction of the taker's order in the YES book: "bid" buys YES, "ask" sells YES.
    "taker_book_side": pl.String,
    "taker_outcome_side": pl.String,
    "is_block_trade": pl.Boolean,
}

MARKET_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "ticker": pl.String,
    "event_ticker": pl.String,
    "yes_sub_title": pl.String,
    "status": pl.String,
    "result": pl.String,
    "open_ts": _TS,
    "close_ts": _TS,
    "settlement_ts": _TS,
    "volume_e2": pl.Int64,
    "settlement_value_e4": pl.Int32,
    "competitor_id": pl.String,
    "rules_primary": pl.String,
}

EVENT_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "event_ticker": pl.String,
    "series_ticker": pl.String,
    "title": pl.String,
    "sub_title": pl.String,
}


def _ts(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def trades_frame(raw: Iterable[Json]) -> pl.DataFrame:
    rows = [
        {
            "trade_id": t["trade_id"],
            "ticker": t["ticker"],
            "created_ts": _ts(t["created_time"]),
            "yes_price_e4": price_e4(t["yes_price_dollars"]),
            "count_e2": count_e2(t["count_fp"]),
            "taker_book_side": t.get("taker_book_side"),
            "taker_outcome_side": t.get("taker_outcome_side") or t.get("taker_side"),
            "is_block_trade": bool(t.get("is_block_trade", False)),
        }
        for t in raw
    ]
    return pl.DataFrame(rows, schema=TRADE_SCHEMA).sort("created_ts", "trade_id")


def markets_frame(raw: Iterable[Json]) -> pl.DataFrame:
    rows = []
    for m in raw:
        settlement = m.get("settlement_value_dollars")
        rows.append(
            {
                "ticker": m["ticker"],
                "event_ticker": m["event_ticker"],
                "yes_sub_title": m.get("yes_sub_title"),
                "status": m.get("status"),
                "result": m.get("result") or None,
                "open_ts": _ts(m.get("open_time")),
                "close_ts": _ts(m.get("close_time")),
                "settlement_ts": _ts(m.get("settlement_ts")),
                "volume_e2": count_e2(m.get("volume_fp") or "0"),
                "settlement_value_e4": None if settlement in (None, "") else price_e4(settlement),
                "competitor_id": (m.get("custom_strike") or {}).get("ufc_competitor"),
                "rules_primary": m.get("rules_primary"),
            }
        )
    return pl.DataFrame(rows, schema=MARKET_SCHEMA).sort("ticker")


def _write_atomic(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    frame.write_parquet(tmp)
    tmp.replace(path)


@dataclass
class BackfillSummary:
    events_seen: int = 0
    events_written: int = 0
    events_skipped: int = 0
    trades_written: int = 0


def backfill_series(
    client: KalshiPublic,
    series_ticker: str,
    out_dir: Path,
    *,
    limit: int | None = None,
    refresh: bool = False,
    log: Callable[[str], None] = print,
) -> BackfillSummary:
    """Fetch every event of a series. Settled events already on disk are skipped."""
    summary = BackfillSummary()
    events = []
    for event in client.events(series_ticker):
        events.append(
            {
                "event_ticker": event["event_ticker"],
                "series_ticker": series_ticker,
                "title": event.get("title"),
                "sub_title": event.get("sub_title"),
            }
        )
    _write_atomic(
        pl.DataFrame(events, schema=EVENT_SCHEMA), out_dir / "events" / f"{series_ticker}.parquet"
    )

    for event in events[:limit]:
        ticker = event["event_ticker"]
        summary.events_seen += 1
        markets_path = out_dir / "markets" / series_ticker / f"{ticker}.parquet"
        trades_path = out_dir / "trades" / series_ticker / f"{ticker}.parquet"
        if not refresh and markets_path.exists() and trades_path.exists():
            statuses = pl.read_parquet(markets_path, columns=["status"])["status"]
            if (statuses == "finalized").all():
                summary.events_skipped += 1
                continue

        markets = markets_frame(client.markets(ticker))
        trades = trades_frame(
            trade for market in markets["ticker"] for trade in client.trades(market)
        )
        _write_atomic(trades, trades_path)
        _write_atomic(markets, markets_path)  # written last: its presence marks completion
        summary.events_written += 1
        summary.trades_written += trades.height
        log(f"{ticker}: {markets.height} markets, {trades.height} trades")
    return summary


def load_markets(out_dir: Path, series_ticker: str) -> pl.DataFrame:
    return pl.read_parquet(out_dir / "markets" / series_ticker / "*.parquet")


def load_trades(out_dir: Path, series_ticker: str) -> pl.DataFrame:
    return pl.read_parquet(out_dir / "trades" / series_ticker / "*.parquet")


def reconcile_volume(markets: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Compare each market's volume summed from the tape with the exchange's own figure."""
    tape = trades.group_by("ticker").agg(
        tape_volume_e2=pl.col("count_e2").sum(), trade_count=pl.len()
    )
    return (
        markets.select("ticker", "event_ticker", "volume_e2")
        .join(tape, on="ticker", how="left")
        .with_columns(pl.col("tape_volume_e2").fill_null(0), pl.col("trade_count").fill_null(0))
        .with_columns(diff_e2=pl.col("tape_volume_e2") - pl.col("volume_e2"))
        .sort("ticker")
    )
