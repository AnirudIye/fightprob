from datetime import date
from typing import Any

import numpy as np
import polars as pl
import pytest
from synthetic import make_league

from fightprob.models.antisym import AntisymmetricBinary, AntisymmetricThreeWay
from fightprob.models.round_score import RoundScorer, judge_rows, round_pairs

FAST: dict[str, Any] = {"max_iter": 40}
FIGHTS, ROUNDS, JUDGE_ROUNDS = make_league()
CUT = date(2021, 1, 1)


def test_binary_model_is_exactly_mirror_symmetric() -> None:
    rng = np.random.default_rng(0)
    anti, sym = rng.normal(size=(800, 3)), rng.normal(size=(800, 2))
    labels = (anti[:, 0] + rng.normal(size=800) > 0).astype(float)
    model = AntisymmetricBinary(**FAST).fit(anti, sym, labels)
    forward, mirrored = model.predict(anti, sym), model.predict(-anti, sym)
    assert forward + mirrored == pytest.approx(1.0)
    assert ((forward > 0.5) == (labels == 1)).mean() > 0.7


def test_three_way_model_swaps_a_and_b_under_mirroring() -> None:
    rng = np.random.default_rng(1)
    anti, sym = rng.normal(size=(1200, 2)), rng.normal(size=(1200, 1))
    draw = rng.uniform(size=1200)
    labels = np.where(draw < 0.6, 0, np.where(anti[:, 0] + rng.normal(size=1200) > 0, 1, 2))
    model = AntisymmetricThreeWay(**FAST).fit(anti, sym, labels)
    forward, mirrored = model.predict(anti, sym), model.predict(-anti, sym)
    assert forward.sum(axis=1) == pytest.approx(1.0)
    assert forward[:, 1] == pytest.approx(mirrored[:, 2])
    assert forward[:, 0] == pytest.approx(mirrored[:, 0])


def test_judge_rows_drop_level_rounds_and_unfinished_final_rounds() -> None:
    pairs = round_pairs(ROUNDS)
    finished = FIGHTS.filter(pl.col("method_class") != "decision").row(0, named=True)
    extra = pl.DataFrame(
        [
            {"fight_id": finished["fight_id"], "judge_id": 0, "judge_name": "judge 0",
             "round": finished["end_round"], "score_a": 10, "score_b": 9},
            {"fight_id": FIGHTS["fight_id"][0], "judge_id": 9, "judge_name": "level",
             "round": 1, "score_a": 10, "score_b": 10},
        ],
        schema=JUDGE_ROUNDS.schema,
    )  # fmt: skip
    rows = judge_rows(pl.concat([JUDGE_ROUNDS, extra]), pairs, FIGHTS)
    assert rows.height == judge_rows(JUDGE_ROUNDS, pairs, FIGHTS).height
    assert rows.filter(pl.col("judge_id") == 9).height == 0


def test_round_scorer_learns_who_won_the_round() -> None:
    rows = judge_rows(JUDGE_ROUNDS, round_pairs(ROUNDS), FIGHTS)
    train, test = rows.filter(pl.col("event_date") < CUT), rows.filter(pl.col("event_date") >= CUT)
    scorer = RoundScorer(AntisymmetricBinary(**FAST)).fit(train)
    picks = scorer.predict(test) > 0.5
    assert (picks == test["for_a"].to_numpy()).mean() > 0.75
    assert 0.0 <= scorer.shared <= 1.0
