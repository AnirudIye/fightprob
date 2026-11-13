from datetime import date
from typing import Any

import numpy as np
import polars as pl
import pytest
from synthetic import make_league, mirror_league

from fightprob.eval.checkpoints import STAT_COLUMNS
from fightprob.eval.metrics import accuracy, log_loss
from fightprob.models.antisym import AntisymmetricBinary, AntisymmetricThreeWay
from fightprob.models.round_score import (
    ATTEMPTS,
    ROUND_RISING,
    ROUND_STATS,
    RoundScorer,
    judge_rows,
    round_features,
    round_pairs,
)
from fightprob.models.state import (
    LAST_ROUND_STATS,
    STATE_RISING,
    checkpoint_states,
    future_rounds,
    state_features,
)
from fightprob.models.winner import (
    BASE_COLUMNS,
    fit_models,
    predict,
    refit_starts,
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


def test_refit_blocks_start_on_the_first_of_a_month_and_cover_the_hold_out() -> None:
    starts = refit_starts(date(2023, 10, 7), date(2024, 12, 31), 6)
    assert starts == [date(2023, 10, 7), date(2024, 4, 1), date(2024, 10, 1)]
    assert refit_starts(date(2024, 1, 31), date(2024, 3, 1), 1) == [
        date(2024, 1, 31), date(2024, 2, 1), date(2024, 3, 1),
    ]  # fmt: skip
    assert refit_starts(date(2024, 5, 5), date(2024, 5, 20), 12) == [date(2024, 5, 5)]
    with pytest.raises(ValueError, match="at least 1"):
        refit_starts(date(2024, 1, 1), date(2025, 1, 1), 0)


def test_refitting_changes_only_later_blocks_and_never_sees_its_own_block() -> None:
    start, second = date(2022, 6, 1), date(2023, 6, 1)
    arguments = (ROUNDS, JUDGE_ROUNDS, date(2020, 1, 1), start, None)
    _, frozen, weights = walk_forward(FIGHTS, *arguments, **FAST)
    _, refit, refit_weights = walk_forward(FIGHTS, *arguments, refit_months=12, **FAST)
    assert refit_weights == pytest.approx(weights)
    keys = ["fight_id", "after_round"]
    assert refit.select(keys).rows() == frozen.select(keys).rows()
    joined = frozen.join(refit, on=keys, suffix="_refit")
    first_block = joined.filter(pl.col("event_date") < second)
    later = joined.filter(pl.col("event_date") >= second)
    # Before the first refit the two are the same model; after it they are not.
    assert first_block["p_stack_refit"].to_numpy() == pytest.approx(first_block["p_stack"])
    assert first_block.height > 0 and later.height > 0
    moved = (later["p_stack_refit"] - later["p_stack"]).abs().to_numpy()
    assert moved.max() > 1e-6

    # Reversing every result from the last block on must change nothing: each block is
    # predicted by models fitted on earlier fights only.
    last = refit_starts(start, max(FIGHTS["event_date"].to_list()), 12)[-1]
    assert last > second
    flipped = pl.when(pl.col("outcome") == "a").then(pl.lit("b")).otherwise(pl.lit("a"))
    changed = FIGHTS.with_columns(
        outcome=pl.when(pl.col("event_date") >= last).then(flipped).otherwise(pl.col("outcome"))
    )
    _, again, _ = walk_forward(changed, *arguments, refit_months=12, **FAST)
    assert again["p_stack"].to_numpy() == pytest.approx(refit["p_stack"].to_numpy())


def test_rising_columns_can_only_raise_the_probability() -> None:
    rng = np.random.default_rng(0)
    anti, sym = rng.normal(size=(400, 2)), np.zeros((400, 1))
    labels = (rng.random(400) < 0.5).astype(float)
    model = AntisymmetricBinary((0,), **FAST).fit(anti, sym, labels)
    grid = np.column_stack([np.linspace(-2, 2, 50), np.zeros(50)])
    assert np.all(np.diff(model.predict(grid, np.zeros((50, 1)))) >= -1e-9)


def test_rising_columns_hold_every_statistic_but_the_attempt_counts() -> None:
    """The constraints pick feature columns by position: give each statistic its own value,
    read the features back, and check that exactly the attempt counts are left free."""
    values = {name: 10.0 * (i + 1) for i, name in enumerate(STAT_COLUMNS)}
    values |= {f"last_{name}": 600.0 + i for i, name in enumerate(LAST_ROUND_STATS)}
    values["rounds_led"] = 500.0
    states = pl.DataFrame(
        {f"{name}_a": [value] for name, value in values.items()}
        | {f"{name}_b": [0.0] for name in values}
        | {"prior": [0.5], "after_round": [1], "scheduled_rounds": [3]}
        | {"card_lead": [700.0], "last_round_lead": [800.0]}
    )
    names = {value: name for name, value in values.items()}
    names |= {0.0: "prior_logit", 700.0: "card_lead", 800.0: "last_round_lead"}
    state_layout = [names[value] for value in state_features(states)[0][0]]
    assert {n for i, n in enumerate(state_layout) if i not in STATE_RISING} == set(ATTEMPTS)
    assert max(STATE_RISING) < len(state_layout)

    pairs = pl.DataFrame(
        {f"{name}_a": [10.0 * (i + 1)] for i, name in enumerate(ROUND_STATS)}
        | {f"{name}_b": [0.0] for name in ROUND_STATS}
        | {"prior": [0.5], "round": [1]}
    )
    stats = {10.0 * (i + 1): name for i, name in enumerate(ROUND_STATS)}
    round_layout = [stats.get(value) for value in round_features(pairs)[0][0]]
    assert {n for i, n in enumerate(round_layout) if i not in ROUND_RISING} == set(ATTEMPTS)
    assert max(ROUND_RISING) < len(round_layout)


def test_reading_every_break_from_the_same_table_changes_nothing() -> None:
    plain = fit_models(FIGHTS, ROUNDS, JUDGE_ROUNDS, CUT, None, **FAST)
    same = fit_models(
        FIGHTS, ROUNDS, JUDGE_ROUNDS, CUT, None, as_read=lambda table, k: table, **FAST
    )
    later = FIGHTS.filter(pl.col("event_date") >= CUT)
    for column in ("p_sim", "p_direct", "p_logistic"):
        assert (
            predict(same, later, ROUNDS)[column].to_list()
            == predict(plain, later, ROUNDS)[column].to_list()
        )


def test_each_break_is_built_from_its_own_reading() -> None:
    asked: list[int] = []

    def reading(table: pl.DataFrame, k: int) -> pl.DataFrame:
        asked.append(k)
        return table

    fit_models(FIGHTS, ROUNDS, JUDGE_ROUNDS, CUT, None, as_read=reading, **FAST)
    assert asked == [1, 2, 3, 4]
