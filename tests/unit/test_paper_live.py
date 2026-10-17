from datetime import UTC, date, datetime

import polars as pl
import pytest

from fightprob.markets.books import Level
from fightprob.paper import live

BELL = datetime(2026, 10, 18, 2, 0, tzinfo=UTC)


def _page(rounds: int, red: int = 1, blue: int = 2) -> dict[str, object]:
    def entry(number: int, landed: int) -> dict[str, object]:
        return {
            "RoundNumber": number,
            "Knockdowns": 0,
            "SigStrikesLanded": landed,
            "SigStrikesAttempted": 2 * landed,
            "ControlTime": "1:05",
            "SigHeadStrikesLanded": landed - 1,
        }

    return {
        "RoundStats": [
            {"FighterId": blue, "Rounds": [entry(r, 5) for r in range(1, rounds + 1)]},
            {"FighterId": red, "Rounds": [entry(r, 9) for r in range(1, rounds + 1)]},
        ]
    }


def test_round_statistics_are_read_from_the_feed_with_red_as_fighter_a() -> None:
    rows = live.round_rows(_page(2), "f1", a_id=1)
    first = rows.filter((pl.col("round") == 1) & (pl.col("side") == "a")).row(0, named=True)
    assert (first["sig_landed"], first["sig_att"], first["head_landed"]) == (9, 18, 8)
    assert first["ctrl_s"] == 65  # "1:05" on the clock
    assert first["td_landed"] is None  # not in the page: left empty, as in the official table
    assert live.has_round(rows, 2) and not live.has_round(rows, 3)


def test_the_card_puts_the_red_corner_first() -> None:
    event = {
        "StartTime": "2026-10-17T21:00Z",
        "FightCard": [
            {
                "FightId": 13300,
                "RuleSet": {"PossibleRounds": 5},
                "Fighters": [
                    {
                        "FighterId": 2,
                        "Corner": "Blue",
                        "Name": {"FirstName": "Mike", "LastName": "Malott"},
                    },
                    {
                        "FighterId": 1,
                        "Corner": "Red",
                        "Name": {"FirstName": "Joaquin", "LastName": "Buckley"},
                    },
                ],
            },
        ],
    }
    (row,) = live.card(event).iter_rows(named=True)
    assert (row["fighter_a"], row["a_id"], row["scheduled_rounds"]) == ("Joaquin Buckley", 1, 5)
    assert row["event_date"] == date(2026, 10, 17)


def test_yes_is_bought_against_no_bids_and_no_against_yes_bids() -> None:
    book = {
        "orderbook_fp": {
            "yes_dollars": [["0.30", "10"]],
            "no_dollars": [["0.55", "4"], ["0.60", "2"]],
        }
    }
    found = live.ladders(book)
    assert found["yes"] == [Level(4000, 200), Level(4500, 400)]  # 1 - 0.60, 1 - 0.55
    assert found["no"] == [Level(7000, 1000)]


def test_a_take_stops_at_the_limit_and_at_the_cap() -> None:
    ladder = [Level(4000, 100_00), Level(4500, 1000_00), Level(6000, 1000_00)]
    fill = live.take(ladder, limit=0.50, cap=100.0)
    assert fill.contracts == pytest.approx(100 + 60 / 0.45, abs=0.01)
    assert fill.paid == pytest.approx(100.0, abs=0.01)
    assert fill.fee > 0
    assert live.take(ladder, limit=0.30, cap=100.0).contracts == 0


def test_the_model_is_not_run_without_a_pre_fight_price_or_a_round() -> None:
    frame = live.fight_frame("f1", date(2026, 10, 17), 3, None)
    rounds = live.round_rows(_page(1), "f1", a_id=1)
    assert live.chances(None, frame, rounds).height == 0  # type: ignore[arg-type]
    priced = live.fight_frame("f1", date(2026, 10, 17), 3, 0.5)
    assert live.chances(None, priced, rounds.clear()).height == 0  # type: ignore[arg-type]
