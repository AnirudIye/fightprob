from datetime import UTC, date, datetime

import polars as pl
import pytest

from fightprob.markets.market_map import EventKey, fights_frame, parse_event_ticker
from fightprob.markets.tape import EVENT_SCHEMA, MARKET_SCHEMA


def test_parses_event_ticker() -> None:
    assert parse_event_ticker("KXUFCFIGHT-26OCT10ALLDUN") == EventKey(
        series="KXUFCFIGHT", event_date=date(2026, 10, 10), code="ALLDUN"
    )
    assert parse_event_ticker("KXUFCFIGHT-25MAY10ALDZAH").event_date == date(2025, 5, 10)


def test_rejects_malformed_ticker() -> None:
    with pytest.raises(ValueError):
        parse_event_ticker("KXUFCFIGHT")


def _market(ticker: str, event: str, fighter: str, result: str | None) -> dict[str, object]:
    return {
        "ticker": ticker,
        "event_ticker": event,
        "yes_sub_title": fighter,
        "status": "finalized",
        "result": result,
        "open_ts": datetime(2026, 10, 5, tzinfo=UTC),
        "close_ts": datetime(2026, 10, 11, 3, tzinfo=UTC),
        "settlement_ts": datetime(2026, 10, 11, 3, 5, tzinfo=UTC),
        "volume_e2": 1000,
        "settlement_value_e4": 10_000 if result == "yes" else 0,
        "competitor_id": None,
        "rules_primary": None,
    }


def test_fights_frame_pairs_markets_and_finds_the_winner() -> None:
    event = "KXUFCFIGHT-26OCT10ALLDUN"
    events = pl.DataFrame(
        [{"event_ticker": event, "series_ticker": "KXUFCFIGHT", "title": "Allen vs Duncan",
          "sub_title": "Allen vs Duncan"}],
        schema=EVENT_SCHEMA,
    )  # fmt: skip
    markets = pl.DataFrame(
        [
            _market(f"{event}-DUN", event, "Chris Duncan", "no"),
            _market(f"{event}-ALL", event, "Brendan Allen", "yes"),
            _market("KXUFCFIGHT-26OCT10SOLO-ONE", "KXUFCFIGHT-26OCT10SOLO", "Solo", None),
        ],
        schema=MARKET_SCHEMA,
    )
    fights = fights_frame(events, markets)
    assert fights.height == 1  # the one-sided event is dropped
    row = fights.row(0, named=True)
    assert (row["fighter_a"], row["fighter_b"]) == ("Brendan Allen", "Chris Duncan")
    assert row["winner"] == "Brendan Allen"
    assert row["event_date"] == date(2026, 10, 10)
    assert row["volume_e2"] == 2000
    assert row["title"] == "Allen vs Duncan"
