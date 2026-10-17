from datetime import UTC, datetime

import polars as pl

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
