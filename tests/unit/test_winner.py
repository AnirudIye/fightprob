from datetime import date
from typing import Any

import numpy as np
import polars as pl
import pytest
from synthetic import make_league, mirror_league

from fightprob.eval.metrics import accuracy, log_loss
from fightprob.models.antisym import AntisymmetricBinary, AntisymmetricThreeWay
from fightprob.models.round_score import RoundScorer, judge_rows, round_pairs
from fightprob.models.state import checkpoint_states, future_rounds, state_features
from fightprob.models.winner import (
    BASE_COLUMNS,
    fit_models,
    predict,
    round_probabilities,
    walk_forward,
)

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


def test_states_only_use_completed_rounds() -> None:
    scorer = RoundScorer(AntisymmetricBinary(**FAST)).fit(
        judge_rows(JUDGE_ROUNDS, round_pairs(ROUNDS), FIGHTS)
    )
    probabilities = round_probabilities(scorer, FIGHTS, ROUNDS)
    states = checkpoint_states(FIGHTS, ROUNDS, probabilities)
    # Rewriting every later round must leave each checkpoint untouched.
    changed = ROUNDS.with_columns(
        sig_landed=pl.when(pl.col("round") >= 2).then(99).otherwise(pl.col("sig_landed"))
    )
    after_one = states.filter(pl.col("after_round") == 1)
    again = checkpoint_states(FIGHTS, changed, probabilities).filter(pl.col("after_round") == 1)
    assert state_features(after_one)[0] == pytest.approx(state_features(again)[0])
    targets = future_rounds(states)
    assert (targets["target_round"] > targets["after_round"]).all()
    assert (targets["target_round"] <= targets["scheduled_rounds"]).all()


def test_pipeline_beats_the_prior_and_is_mirror_symmetric() -> None:
    models = fit_models(FIGHTS, ROUNDS, JUDGE_ROUNDS, CUT, None, **FAST)
    later = FIGHTS.filter(pl.col("event_date") >= CUT)
    scored = predict(models, later, ROUNDS).with_columns(p_prior=pl.col("prior"))
    for name in (*BASE_COLUMNS, "p_decision", "p_distance"):
        assert scored[name].is_between(0, 1).all(), name
    metrics = scored.select(
        sim=accuracy("p_sim"), direct=accuracy("p_direct"), prior=accuracy("p_prior"),
        sim_loss=log_loss("p_sim"), prior_loss=log_loss("p_prior"),
    ).row(0, named=True)  # fmt: skip
    assert metrics["sim"] > metrics["prior"]
    assert metrics["direct"] > metrics["prior"]
    assert metrics["sim_loss"] < metrics["prior_loss"]

    mirrored = predict(models, *mirror_league(later, ROUNDS, JUDGE_ROUNDS)[:2])
    joined = scored.join(mirrored, on=["fight_id", "after_round"], suffix="_m")
    for name in BASE_COLUMNS:
        assert (joined[name] + joined[f"{name}_m"]).to_numpy() == pytest.approx(1.0), name


def test_walk_forward_never_scores_fights_it_trained_on() -> None:
    validation, holdout, weights = walk_forward(
        FIGHTS, ROUNDS, JUDGE_ROUNDS, date(2020, 1, 1), date(2022, 6, 1), None, **FAST
    )
    validation_dates = validation["event_date"].to_list()
    assert min(validation_dates) >= date(2020, 1, 1)
    assert max(validation_dates) < date(2022, 6, 1)
    assert min(holdout["event_date"].to_list()) >= date(2022, 6, 1)
    assert len(weights) == len(BASE_COLUMNS)
    assert holdout["p_stack"].is_between(0, 1).all()
    assert "p_stack" not in validation.columns
