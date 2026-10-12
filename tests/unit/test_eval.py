from datetime import date
from typing import Any

import polars as pl
import pytest

from fightprob.eval.baselines import score
from fightprob.eval.checkpoints import STAT_COLUMNS, build_checkpoints

Json = dict[str, Any]


def _fight(fight_id: str, outcome: str, end_round: int, prior: float | None, **extra: Any) -> Json:
    return {
        "fight_id": fight_id,
        "event_date": date(2024, 1, 1),
        "outcome": outcome,
        "method_class": "decision",
        "end_round": end_round,
        "scheduled_rounds": 3,
        "modern_format": True,
        "prior": prior,
        **extra,
    }


def _round(fight_id: str, number: int, side: str, sig: int, total: int | None = None) -> Json:
    row: Json = {name: 0 for name in STAT_COLUMNS}
    row.update(fight_id=fight_id, round=number, side=side, sig_landed=sig)
    row["total_landed"] = sig if total is None else total
    row["ctrl_s"] = None if side == "b" else 30
    return row


FIGHTS = pl.DataFrame(
    [
        _fight("dec", "b", 3, 0.7),  # three-round decision: checkpoints after rounds 1 and 2
        _fight("fin", "a", 2, None),  # finished in round 2: one checkpoint
        _fight("r1", "a", 1, 0.6),  # finished in round 1: never reaches a checkpoint
        _fight("draw", "draw", 3, 0.5),
        _fight("old", "a", 3, 0.5, modern_format=False),
    ],
    schema_overrides={"prior": pl.Float64},
)
ROUNDS = pl.DataFrame(
    [
        _round("dec", 1, "a", 20), _round("dec", 1, "b", 10),
        _round("dec", 2, "a", 5), _round("dec", 2, "b", 30),
        _round("dec", 3, "a", 50), _round("dec", 3, "b", 0),
        _round("fin", 1, "a", 7, total=9), _round("fin", 1, "b", 7, total=12),
        _round("fin", 2, "a", 40), _round("fin", 2, "b", 1),
        _round("r1", 1, "a", 9), _round("r1", 1, "b", 2),
        _round("draw", 1, "a", 9), _round("draw", 1, "b", 2),
        _round("old", 1, "a", 9), _round("old", 1, "b", 2),
    ],
    schema_overrides={"ctrl_s": pl.Int32},
)  # fmt: skip


def test_checkpoints_exist_only_while_the_fight_is_still_going() -> None:
    checkpoints = build_checkpoints(FIGHTS, ROUNDS)
    assert checkpoints.select("fight_id", "after_round").rows() == [
        ("dec", 1),
        ("dec", 2),
        ("fin", 1),
    ]


def test_checkpoint_statistics_are_cumulative_and_never_see_later_rounds() -> None:
    checkpoints = build_checkpoints(FIGHTS, ROUNDS)
    after_two = checkpoints.row(by_predicate=pl.col("after_round") == 2, named=True)
    # Round 3 (50 strikes for A) must not leak into the checkpoint after round 2.
    assert (after_two["sig_landed_a"], after_two["sig_landed_b"]) == (25, 40)
    assert (after_two["rounds_led_a"], after_two["rounds_led_b"]) == (1, 1)
    assert (after_two["ctrl_s_a"], after_two["ctrl_s_b"]) == (60, 0)  # missing control time is 0
    assert after_two["a_won"] is False


def test_baselines_score_correct_wrong_and_coin_flip_picks() -> None:
    scored = score(build_checkpoints(FIGHTS, ROUNDS))
    after_one = scored.row(by_predicate=pl.col("after_round") == 1, named=True)
    assert after_one["fights"] == 2
    # "dec": prior 0.7 picks A, B won -> wrong. "fin": no prior -> coin flip.
    assert after_one["prefight_favourite"] == pytest.approx((0 + 0.5) / 2)
    # "dec": A leads 20-10, wrong. "fin": tied on significant strikes, B leads on total, wrong.
    assert after_one["strike_leader"] == pytest.approx(0.0)
    after_two = scored.row(by_predicate=pl.col("after_round") == 2, named=True)
    assert after_two["strike_leader"] == pytest.approx(1.0)  # B leads 40-25 and B won
    # One round each, so the rounds leader falls back to the strike leader.
    assert after_two["rounds_leader"] == pytest.approx(1.0)
