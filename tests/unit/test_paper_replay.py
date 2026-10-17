from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from fightprob.markets.tape import TRADE_SCHEMA
from fightprob.paper import live, replay, settle

BELL = datetime(2026, 10, 11, 2, 0, tzinfo=UTC)


def _trade(seconds: float, yes_price: float, count: int, bought_yes: bool) -> dict[str, object]:
    return {
        "trade_id": f"t{seconds}",
        "ticker": "M",
        "created_ts": BELL + timedelta(seconds=seconds),
        "yes_price_e4": round(yes_price * 1e4),
        "count_e2": count * 100,
        "taker_book_side": "bid" if bought_yes else "ask",
        "taker_outcome_side": "yes",
        "is_block_trade": False,
    }


def test_a_book_from_the_tape_offers_the_next_purchases_at_their_prices() -> None:
    trades = pl.DataFrame(
        [
            _trade(1, 0.40, 5, True),
            _trade(10, 0.42, 7, True),
            _trade(12, 0.60, 3, False),
            _trade(40, 0.30, 9, True),
        ],
        schema=TRADE_SCHEMA,
    )  # the first is before the order arrives, the last after the break
    clock = replay.Clock(BELL)
    found = live.ladders(replay.tape_books(trades, clock)("M"))
    assert [(level.price_e4, level.size_e2) for level in found["yes"]] == [(4200, 700)]
    assert [(level.price_e4, level.size_e2) for level in found["no"]] == [(4000, 300)]


def test_a_recording_is_made_from_the_saved_event(tmp_path: Path) -> None:
    event = {
        "FightCard": [
            {
                "FightId": 7,
                "FightNightTracking": [
                    {
                        "ActionId": 2,
                        "Type": "round_end",
                        "RoundNumber": 1,
                        "Timestamp": "2026-10-11T02:00:00Z",
                    },
                    {
                        "ActionId": 1,
                        "Type": "round_start",
                        "RoundNumber": 1,
                        "Timestamp": "2026-10-11T01:55:00Z",
                    },
                ],
            }
        ]
    }
    first, last = replay.write_recording(event, tmp_path, timedelta(seconds=10))
    assert (first, last) == (BELL - timedelta(seconds=290), BELL + timedelta(seconds=10))
    recording = live.Recording(tmp_path)
    recording.update(BELL + timedelta(seconds=9))
    assert recording.fight(7)["bells"] == {} and not recording.final(BELL)
    recording.update(BELL + timedelta(minutes=2))
    assert recording.fight(7)["bells"] == {1: BELL} and recording.final(BELL + timedelta(minutes=2))


def test_a_saved_page_shows_only_the_rounds_ended_by_then(tmp_path: Path) -> None:
    import gzip
    import json

    page = {
        "Result": {"Method": "Decision"},
        "RoundStats": [{"FighterId": 1, "Rounds": [{"RoundNumber": 1}, {"RoundNumber": 2}]}],
    }
    with gzip.open(tmp_path / "7.json.gz", "wt") as handle:
        json.dump(page, handle)
    event = {
        "FightCard": [
            {
                "FightId": 7,
                "FightNightTracking": [
                    {"Type": "round_end", "RoundNumber": 1, "Timestamp": "2026-10-11T02:00:00Z"},
                    {"Type": "round_end", "RoundNumber": 2, "Timestamp": "2026-10-11T02:06:00Z"},
                ],
            }
        ]
    }
    clock = replay.Clock(BELL + timedelta(minutes=1))
    shown = replay.fight_pages(event, tmp_path, clock)(7)
    assert shown is not None and shown["Result"] == {}
    assert [r["RoundNumber"] for r in shown["RoundStats"][0]["Rounds"]] == [1]


def test_settling_pays_the_side_that_matches_the_result() -> None:
    orders = pl.DataFrame(
        {
            "rule": ["decision", "lasts", "distance"],
            "ticker": ["D", "L", "X"],
            "side": ["yes", "no", "yes"],
            "contracts": [100.0, 50.0, 0.0],
            "paid": [40.0, 30.0, 0.0],
            "fee": [1.0, 1.0, 0.0],
        },
    )
    results = pl.DataFrame({"ticker": ["D", "L", "X"], "result": ["yes", "yes", "no"]})
    settled = settle.settle(orders, results)
    assert settled["pnl"].to_list() == pytest.approx([59.0, -31.0, 0.0])
    table = {row["rule"]: row for row in settle.summary(settled).iter_rows(named=True)}
    assert table["all"]["buys"] == 2 and table["all"]["profit"] == pytest.approx(28.0)
    assert table["all"]["return"] == pytest.approx(28.0 / 72.0)
