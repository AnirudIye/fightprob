from datetime import date
from typing import Any

import polars as pl
import pytest
from synthetic import make_league

from fightprob.data.profiles import PROFILE_COLUMNS, attach_profiles, fighter_profiles
from fightprob.models.round_score import ROUND_STATS


def _fight(
    fight_id: str, day: date, a: str, b: str, outcome: str, method: str = "decision"
) -> dict[str, Any]:
    return {"fight_id": fight_id, "event_date": day, "fighter_a": a, "fighter_b": b,
            "outcome": outcome, "method_class": method, "scheduled_rounds": 3}  # fmt: skip


def _rounds(fight_id: str, sig_a: int, sig_b: int, count: int = 3) -> list[dict[str, Any]]:
    rows = []
    for number in range(1, count + 1):
        for side, sig in (("a", sig_a), ("b", sig_b)):
            row: dict[str, Any] = {name: 0 for name in ROUND_STATS}
            row.update(fight_id=fight_id, round=number, side=side, sig_landed=sig)
            rows.append(row)
    return rows


FIGHTS = pl.DataFrame(
    [
        _fight("one", date(2020, 1, 1), "Ann", "Bea", "a", "ko_tko"),
        _fight("two", date(2020, 6, 1), "Ann", "Cat", "b"),
        _fight("three", date(2021, 1, 1), "Ann", "Dee", "a"),
    ]
)
ROUNDS = pl.DataFrame(
    _rounds("one", 30, 10, count=1) + _rounds("two", 10, 20) + _rounds("three", 25, 5)
)


def _profile(frame: pl.DataFrame, fight_id: str, side: str) -> dict[str, Any]:
    return frame.row(
        by_predicate=(pl.col("fight_id") == fight_id) & (pl.col("side") == side), named=True
    )


def test_profile_counts_only_earlier_fights() -> None:
    profiles = fighter_profiles(FIGHTS, ROUNDS)
    assert _profile(profiles, "one", "a")["fights"] == 0
    assert _profile(profiles, "one", "a")["days_since_last"] is None
    third = _profile(profiles, "three", "a")
    assert third["fights"] == 2
    assert third["days_since_last"] == 214
    # One win by finish and one loss on points in two fights, blended with three average ones.
    average_win = 0.5
    assert third["win_rate"] == pytest.approx((1 + 3 * average_win) / 5)
    # 60 landed and 70 absorbed over the four rounds fought so far.
    assert third["sig_margin_per_round"] == pytest.approx((60 - 70) / (4 + 3))
    assert _profile(profiles, "three", "b")["fights"] == 0  # Dee is making her debut


def test_changing_a_later_fight_does_not_change_an_earlier_profile() -> None:
    before = fighter_profiles(FIGHTS, ROUNDS)
    rewritten = FIGHTS.with_columns(
        outcome=pl.when(pl.col("fight_id") == "three")
        .then(pl.lit("b"))
        .otherwise(pl.col("outcome"))
    )
    after = fighter_profiles(rewritten, ROUNDS)
    for fight_id in ("one", "two"):
        first, second = _profile(before, fight_id, "a"), _profile(after, fight_id, "a")
        for name in ("fights", "sig_margin_per_round", "finished_rate"):
            assert first[name] == second[name], (fight_id, name)


def test_the_average_fighter_is_taken_from_earlier_dates_only() -> None:
    finished_later = FIGHTS.with_columns(
        method_class=pl.when(pl.col("fight_id") == "three")
        .then(pl.lit("submission"))
        .otherwise(pl.col("method_class"))
    )
    before, after = fighter_profiles(FIGHTS, ROUNDS), fighter_profiles(finished_later, ROUNDS)
    rates = ("win_rate", "finish_win_rate", "finished_rate", "decision_rate")
    for side in ("a", "b"):
        first, second = _profile(before, "three", side), _profile(after, "three", side)
        assert all(first[name] == second[name] for name in rates)
    # Dee's debut: the two earlier fights had one finish among their four sides' wins.
    assert _profile(before, "three", "b")["finish_win_rate"] == pytest.approx(1 / 4)
    assert _profile(before, "one", "a")["win_rate"] is None  # nothing earlier to average


def test_two_fights_on_one_date_do_not_see_each_other() -> None:
    same_day = FIGHTS.with_columns(
        event_date=pl.when(pl.col("fight_id") == "two")
        .then(date(2020, 1, 1))
        .otherwise(pl.col("event_date"))
    )
    profiles = fighter_profiles(same_day, ROUNDS)
    assert _profile(profiles, "one", "a")["fights"] == 0
    assert _profile(profiles, "two", "a")["fights"] == 0
    assert _profile(profiles, "three", "a")["fights"] == 2


def test_attach_adds_a_column_per_side_and_keeps_every_fight() -> None:
    fights, rounds, _ = make_league(60)
    attached = attach_profiles(fights, rounds)
    assert attached.height == fights.height
    for name in PROFILE_COLUMNS:
        assert f"prof_{name}_a" in attached.columns and f"prof_{name}_b" in attached.columns
