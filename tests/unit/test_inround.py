from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from fightprob.models.inround import InRound, moments, with_base

START = datetime(2024, 3, 2, 3, 0, tzinfo=UTC)


def _fight(fight_id: str, outcome: str, method: str, end_round: int, end_s: int) -> dict[str, Any]:
    return {
        "fight_id": fight_id, "event_date": date(2024, 3, 2), "outcome": outcome,
        "method_class": method, "end_round": end_round, "end_time_s": end_s,
        "scheduled_rounds": 3, "modern_format": True,
    }  # fmt: skip


def _tables() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    fights = pl.DataFrame(
        [
            _fight("f1", "a", "decision", 3, 300),
            _fight("f2", "a", "ko_tko", 1, 200),  # A finished it at 200 s of round 1
            _fight("f3", "b", "decision", 3, 300),  # no round times
            _fight("f4", "draw", "decision", 3, 300),  # no winner
        ],
        schema_overrides={
            "end_round": pl.Int32,
            "end_time_s": pl.Int32,
            "scheduled_rounds": pl.Int32,
        },
    )
    times = pl.DataFrame(
        [
            {"fight_id": f, "round": r, "start_ts": START + timedelta(seconds=360 * (r - 1)),
             # f1's last round has no logged end: its length comes from the record
             "end_ts": None if (f, r) == ("f1", 3)
             else START + timedelta(seconds=360 * (r - 1) + 300)}
            for f, rounds in (("f1", 3), ("f2", 1), ("f4", 3))
            for r in range(1, rounds + 1)
        ],
        schema_overrides={"round": pl.Int32},
    )  # fmt: skip

    def action(
        fight_id: str, number: int, second: int | None, kind: str, side: str, stamp: int
    ) -> dict[str, Any]:
        return {
            "fight_id": fight_id, "round": number, "elapsed_s": second, "type": kind,
            "corner": "red" if side == "a" else "blue", "side": side,
            "ts": START + timedelta(seconds=360 * (number - 1) + stamp),
        }  # fmt: skip

    actions = pl.DataFrame(
        [
            action("f1", 1, 100, "knockdown", "a", 100),
            action("f1", 1, None, "takedown", "a", 45),  # no second logged: taken from the stamp
            action("f1", 1, None, "reversal", "b", 310),  # stamped after the round ended
            action("f2", 1, 190, "knockdown", "a", 190),
            action("f1", 2, 0, "knockdown", "b", 0),  # logged at the bell
            action("f1", 3, 100, "takedown", "b", 100),
            action("f1", 3, 320, "takedown", "b", 320),  # past the record's 300 s
        ],
        schema_overrides={"round": pl.Int32, "elapsed_s": pl.Int32},
    )
    return fights, actions, times


def _at(frame: pl.DataFrame, fight_id: str, number: int, second: int) -> dict[str, Any]:
    chosen = (pl.col("fight_id") == fight_id) & (pl.col("round") == number)
    return frame.filter(chosen & (pl.col("elapsed_s") == second)).row(0, named=True)


def test_a_knockdown_counts_from_its_second_and_marks_the_next_moment_only() -> None:
    found = moments(*_tables())
    before, after, later = (_at(found, "f1", 1, s) for s in (90, 120, 150))
    assert before["kd_a"] == 0 and before["since_kd_a"] == 300 and not before["after_kd"]
    assert after["kd_a"] == 1 and after["since_kd_a"] == 20 and after["after_kd"]
    assert later["kd_a"] == 1 and later["since_kd_a"] == 50 and not later["after_kd"]
    assert after["kd_b"] == 0 and after["since_kd_b"] == 300
    assert _at(found, "f1", 2, 30)["kd_a"] == 0  # counts start again each round


def test_a_finished_fight_stops_at_the_finish_and_marks_the_minute_before_it() -> None:
    finished = moments(*_tables()).filter(pl.col("fight_id") == "f2")
    assert finished["elapsed_s"].to_list() == [30, 60, 90, 120, 150, 180]
    upcoming = dict(zip(finished["elapsed_s"], finished["finish_next_60"], strict=True))
    assert upcoming[150] == 1 and upcoming[180] == 1 and upcoming[120] == 0
    assert finished["a_won"].all()


def test_an_action_without_a_second_is_timed_from_its_stamp_and_a_late_one_is_dropped() -> None:
    found = moments(*_tables())
    assert _at(found, "f1", 1, 30)["td_a"] == 0 and _at(found, "f1", 1, 60)["td_a"] == 1
    assert _at(found, "f1", 1, 270)["rev_b"] == 0


def test_only_fights_with_a_winner_and_round_times_have_moments() -> None:
    found = moments(*_tables())
    assert set(found["fight_id"].to_list()) == {"f1", "f2"}
    decision = found.filter(pl.col("fight_id") == "f1")
    assert decision.height == 27  # a decision keeps all nine moments of its three rounds
    assert decision["finish_next_60"].to_list() == [0] * 27


def test_a_round_without_a_logged_end_takes_its_length_from_the_record() -> None:
    found = moments(*_tables())
    assert _at(found, "f1", 3, 90)["td_b"] == 0 and _at(found, "f1", 3, 120)["td_b"] == 1
    assert _at(found, "f1", 3, 270)["td_b"] == 1  # the one stamped after 300 s is dropped


def test_a_knockdown_at_the_bell_marks_the_first_moment() -> None:
    first = _at(moments(*_tables()), "f1", 2, 30)
    assert first["kd_b"] == 1 and first["since_kd_b"] == 30 and first["after_kd"]


def _made_up(rows: int = 3000, seed: int = 0) -> pl.DataFrame:
    """Moments where a knockdown lead raises A's chance on top of the base."""
    rng = np.random.default_rng(seed)
    kd_a, kd_b = rng.binomial(1, 0.15, rows), rng.binomial(1, 0.15, rows)
    base = rng.normal(size=rows)
    won = rng.random(rows) < 1 / (1 + np.exp(-(base + 1.5 * (kd_a - kd_b))))
    return pl.DataFrame(
        {
            "fight_id": [f"f{i}" for i in range(rows)],
            "round": rng.integers(1, 4, rows),
            "elapsed_s": rng.choice(np.arange(30, 300, 30), rows),
            "scheduled_rounds": np.full(rows, 3),
            "a_won": won,
            "z_before": base,
            "kd_a": kd_a,
            "kd_b": kd_b,
            "since_kd_a": np.where(kd_a > 0, rng.integers(0, 270, rows), 300).astype(float),
            "since_kd_b": np.where(kd_b > 0, rng.integers(0, 270, rows), 300).astype(float),
            **{
                f"{n}_{side}": rng.poisson(0.2, rows) for n in ("td", "sub", "rev") for side in "ab"
            },
        }
    )


def _swapped(rows: pl.DataFrame) -> pl.DataFrame:
    pairs = [(f"{n}_a", f"{n}_b") for n in ("kd", "since_kd", "td", "sub", "rev")]
    return rows.with_columns(
        *[pl.col(b).alias(a) for a, b in pairs],
        *[pl.col(a).alias(b) for a, b in pairs],
        z_before=-pl.col("z_before"),
        a_won=~pl.col("a_won"),
    )


def test_swapping_the_fighters_turns_the_chance_round() -> None:
    rows = _made_up()
    model = InRound.fit(rows)
    assert model.predict(_swapped(rows)) == pytest.approx(1 - model.predict(rows), abs=1e-12)


def test_with_the_base_fixed_a_knockdown_lead_raises_the_chance() -> None:
    model = InRound.fit(_made_up())
    level = _made_up(1, seed=1).with_columns(
        z_before=pl.lit(0.0), kd_a=pl.lit(0), kd_b=pl.lit(0), since_kd_a=pl.lit(300.0),
        since_kd_b=pl.lit(300.0),
        **{f"{n}_{s}": pl.lit(0) for n in ("td", "sub", "rev") for s in "ab"},
    )  # fmt: skip
    ahead = level.with_columns(kd_a=pl.lit(1), since_kd_a=pl.lit(60.0))
    assert model.predict(ahead)[0] > model.predict(level)[0]


def test_the_base_is_the_prior_in_round_one_and_the_last_break_after_it() -> None:
    fights = pl.DataFrame({"fight_id": ["f1", "f2", "f3"], "prior": [0.6, None, 0.5]})
    scored = pl.DataFrame({"fight_id": ["f1", "f1"], "after_round": [1, 2], "p_stack": [0.7, 0.8]})
    rows = pl.DataFrame(
        {"fight_id": ["f1", "f1", "f1", "f2", "f3", "f3"], "round": [1, 2, 3, 1, 1, 2]},
        schema_overrides={"round": pl.Int32},
    )
    based = with_base(rows, scored, fights)
    # f2 has no prior; f3 has no break after round 1
    assert based.select("fight_id", "round").rows() == [("f1", 1), ("f1", 2), ("f1", 3), ("f3", 1)]
    expected = np.array([0.6, 0.7, 0.8, 0.5])
    assert based["z_before"].to_numpy() == pytest.approx(np.log(expected / (1 - expected)))
