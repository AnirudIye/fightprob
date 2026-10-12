from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl

from fightprob.markets.kalshi import KalshiPublic
from fightprob.markets.tape import (
    backfill_series,
    load_markets,
    load_trades,
    markets_frame,
    reconcile_volume,
    trades_frame,
)

EVENT = "KXUFCFIGHT-26OCT10ALLDUN"

# Shapes copied from real responses of the public API.
RAW_TRADES = [
    {
        "count_fp": "2.79",
        "created_time": "2026-10-11T02:50:34.078129Z",
        "is_block_trade": False,
        "no_price_dollars": "0.0100",
        "taker_book_side": "ask",
        "taker_outcome_side": "no",
        "taker_side": "no",
        "ticker": f"{EVENT}-ALL",
        "trade_id": "07258ba2",
        "yes_price_dollars": "0.9900",
    },
    {
        "count_fp": "93.00",
        "created_time": "2026-10-11T02:44:42Z",
        "is_block_trade": False,
        "no_price_dollars": "0.4800",
        "taker_book_side": "bid",
        "taker_outcome_side": "yes",
        "taker_side": "yes",
        "ticker": f"{EVENT}-ALL",
        "trade_id": "b4b13626",
        "yes_price_dollars": "0.5200",
    },
]


def _raw_market(suffix: str, fighter: str, volume: str, result: str) -> dict[str, object]:
    return {
        "ticker": f"{EVENT}-{suffix}",
        "event_ticker": EVENT,
        "yes_sub_title": fighter,
        "status": "finalized",
        "result": result,
        "open_time": "2026-10-05T16:54:00Z",
        "close_time": "2026-10-11T02:59:48Z",
        "settlement_ts": "2026-10-11T03:05:48.739399Z",
        "volume_fp": volume,
        "settlement_value_dollars": "1.0000" if result == "yes" else "0.0000",
        "custom_strike": {"ufc_competitor": "ad771b96"},
        "rules_primary": "If Brendan Allen wins...",
    }


def test_trades_frame_converts_units_and_sorts_by_time() -> None:
    frame = trades_frame(RAW_TRADES)
    assert frame["trade_id"].to_list() == ["b4b13626", "07258ba2"]
    assert frame["yes_price_e4"].to_list() == [5200, 9900]
    assert frame["count_e2"].to_list() == [9300, 279]
    assert frame["taker_book_side"].to_list() == ["bid", "ask"]
    assert frame["created_ts"][1] == datetime(2026, 10, 11, 2, 50, 34, 78129, tzinfo=UTC)


def test_markets_frame_handles_unsettled_markets() -> None:
    raw = _raw_market("ALL", "Brendan Allen", "95.79", "")
    raw["settlement_value_dollars"] = ""
    row = markets_frame([raw]).row(0, named=True)
    assert row["result"] is None
    assert row["settlement_value_e4"] is None
    assert row["volume_e2"] == 9579
    assert row["competitor_id"] == "ad771b96"


def test_reconcile_volume_reports_the_gap_per_market() -> None:
    markets = markets_frame(
        [
            _raw_market("ALL", "Brendan Allen", "95.79", "yes"),
            _raw_market("DUN", "Chris Duncan", "10.00", "no"),
        ]
    )
    report = reconcile_volume(markets, trades_frame(RAW_TRADES))
    assert report["ticker"].to_list() == [f"{EVENT}-ALL", f"{EVENT}-DUN"]
    assert report["diff_e2"].to_list() == [0, -1000]  # the DUN market has no trades on the tape
    assert report["trade_count"].to_list() == [2, 0]


def test_backfill_writes_one_file_per_event_and_skips_settled_events(tmp_path: Path) -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requests.append(path)
        if path == "/events":
            return httpx.Response(
                200, json={"events": [{"event_ticker": EVENT, "title": "Allen vs Duncan"}]}
            )
        if path == "/markets":
            return httpx.Response(
                200, json={"markets": [_raw_market("ALL", "Brendan Allen", "95.79", "yes")]}
            )
        if path == "/markets/trades":
            return httpx.Response(200, json={"trades": RAW_TRADES})
        return httpx.Response(200, json={})  # historical tier is empty

    client = KalshiPublic(
        httpx.Client(base_url="https://test", transport=httpx.MockTransport(handler)),
        min_interval_s=0.0,
    )
    logged: list[str] = []

    first = backfill_series(client, "KXUFCFIGHT", tmp_path, log=logged.append)
    assert (first.events_written, first.events_skipped, first.trades_written) == (1, 0, 2)
    assert load_trades(tmp_path, "KXUFCFIGHT").height == 2
    assert load_markets(tmp_path, "KXUFCFIGHT")["ticker"].to_list() == [f"{EVENT}-ALL"]
    assert pl.read_parquet(tmp_path / "events" / "KXUFCFIGHT.parquet").height == 1
    assert logged == [f"{EVENT}: 1 markets, 2 trades"]

    requests.clear()
    second = backfill_series(client, "KXUFCFIGHT", tmp_path, log=logged.append)
    assert (second.events_written, second.events_skipped) == (0, 1)
    assert requests == ["/events"]  # nothing re-downloaded for the settled event
