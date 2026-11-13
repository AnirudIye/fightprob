"""The stats-only in-fight winner model: three base models and a stack over them.

Base models, each giving P(fighter A wins) at a round break:

- simulator: finish risk for each remaining round, plus the decision probability from
  the estimated scorecards so far and predicted scoring of the rounds to come;
- direct: a boosted classifier on the state of the fight;
- logistic: a linear update of the prior's log-odds by the evidence of the rounds.

Every model is fitted only on fights before a cut-off date.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.models.antisym import AntisymmetricBinary, AntisymmetricThreeWay
from fightprob.models.logistic import EvidenceModel
from fightprob.models.round_score import ROUND_RISING, RoundScorer, judge_rows, round_pairs
from fightprob.models.simulator import decision_probability, win_probability
from fightprob.models.state import (
    STATE_RISING,
    checkpoint_states,
    future_features,
    future_rounds,
    state_features,
)

Array = NDArray[np.float64]

MAX_ROUNDS = 5
BASE_COLUMNS = ("p_sim", "p_direct", "p_logistic")
# Fixed: over 2021-25, weights fitted on one two-year stretch did worse on the other than these.
STACK_WEIGHTS = (0.25, 0.25, 0.5)
# Finish risk overfits at the boosted models' settings; the scoring of future rounds wants more.
HAZARD_PARAMS = {"max_depth": 3, "min_samples_leaf": 120, "max_iter": 100}
FUTURE_PARAMS = {"max_iter": 300}


def _logit(p: Array) -> Array:
    clipped = np.clip(p, 1e-4, 1 - 1e-4)
    result: Array = np.log(clipped / (1 - clipped))
    return result


@dataclass
class WinnerModels:
    scorer: RoundScorer
    future_scorer: AntisymmetricBinary
    hazard: AntisymmetricThreeWay
    direct: AntisymmetricBinary
    logistic: EvidenceModel


def round_probabilities(
    scorer: RoundScorer, fights: pl.DataFrame, rounds: pl.DataFrame
) -> pl.DataFrame:
    """The scorecard model's P(round goes to A) for every round of every fight."""
    pairs = round_pairs(rounds).join(fights.select("fight_id", "prior"), on="fight_id")
    return pairs.select("fight_id", "round", p_round=pl.Series(scorer.predict(pairs)))


def _hazard_labels(rows: pl.DataFrame) -> NDArray[np.int_]:
    """0 if the target round ends without a finish, 1 if A finishes in it, 2 if B does."""
    finished_here = (pl.col("target_round") == pl.col("end_round")) & (
        pl.col("method_class") != "decision"
    )
    label = pl.when(~finished_here).then(0).when(pl.col("outcome") == "a").then(1).otherwise(2)
    return rows.select(label.alias("label"))["label"].to_numpy().astype(int)


def _direct_features(evidence: EvidenceModel, states: pl.DataFrame) -> tuple[Array, Array]:
    """State features plus the evidence model's log-odds, for the boosted model to correct."""
    anti, sym = state_features(states)
    # Rounded as in `fightprob.models.state.as_features`.
    log_odds = np.round(_logit(evidence.predict(states)["p_model"].to_numpy()), 9)
    return np.column_stack([anti, log_odds]), sym


def fit_models(
    fights: pl.DataFrame,
    rounds: pl.DataFrame,
    judge_rounds: pl.DataFrame,
    before: date,
    position_rounds: pl.DataFrame | None = None,
    *,
    hazard_params: dict[str, Any] | None = None,
    as_read: Callable[[pl.DataFrame, int], pl.DataFrame] | None = None,
    **boosting: Any,
) -> WinnerModels:
    """Fit every base model on fights strictly before `before`.

    The finish-risk model starts from `HAZARD_PARAMS` and the scorer of rounds still to come
    from `FUTURE_PARAMS`. Extra keyword arguments override the boosted models' settings, those
    two included; `hazard_params` overrides them for the finish-risk model alone.

    `as_read(rounds, k)` returns the rounds table as it stood at the break after round `k`.
    When given, the training states for break `k` are built from that table, the scorecard
    model's reading of each round included. The scorecard model is still fitted on `rounds`.
    """
    past = fights.filter(pl.col("event_date") < before)
    scored = judge_rows(judge_rounds, round_pairs(rounds), past)
    scorer = RoundScorer(AntisymmetricBinary(ROUND_RISING, **boosting)).fit(scored)

    if as_read is None:
        states = checkpoint_states(
            past, rounds, round_probabilities(scorer, past, rounds), position_rounds
        )
    else:
        parts = []
        for k in range(1, MAX_ROUNDS):
            table = as_read(rounds, k)
            probabilities = round_probabilities(scorer, past, table)
            parts.append(
                checkpoint_states(past, table, probabilities, position_rounds).filter(
                    pl.col("after_round") == k
                )
            )
        # The order `checkpoint_states` returns its rows in.
        states = pl.concat(parts).sort("event_date", "fight_id", "after_round")
    states = states.filter(pl.col("prior").is_not_null())
    # Finish risk: only rounds the fight actually reached.
    reached = future_rounds(states, MAX_ROUNDS).filter(
        pl.col("target_round") <= pl.col("end_round")
    )
    hazard = AntisymmetricThreeWay(**{**HAZARD_PARAMS, **boosting, **(hazard_params or {})}).fit(
        *future_features(reached), _hazard_labels(reached)
    )

    # Scoring of rounds still to come, learned from how judges scored them.
    judged = reached.join(
        scored.select("fight_id", "judge_id", "for_a", target_round="round"),
        on=["fight_id", "target_round"],
    ).sort("event_date", "fight_id", "after_round", "target_round", "judge_id")
    future_scorer = AntisymmetricBinary(STATE_RISING, **{**FUTURE_PARAMS, **boosting}).fit(
        *future_features(judged), judged["for_a"].cast(pl.Float64).to_numpy()
    )

    evidence = EvidenceModel.fit(states)
    direct = AntisymmetricBinary(STATE_RISING, **boosting).fit(
        *_direct_features(evidence, states), states["a_won"].cast(pl.Float64).to_numpy()
    )
    return WinnerModels(scorer, future_scorer, hazard, direct, evidence)


def predict(
    models: WinnerModels,
    fights: pl.DataFrame,
    rounds: pl.DataFrame,
    position_rounds: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Base-model probabilities for every round-break checkpoint of the given fights."""
    probabilities = round_probabilities(models.scorer, fights, rounds)
    states = (
        checkpoint_states(fights, rounds, probabilities, position_rounds)
        .filter(pl.col("prior").is_not_null())
        .with_row_index("row")
    )
    count = states.height
    after = states["after_round"].to_numpy()
    scheduled = states["scheduled_rounds"].to_numpy()

    # Rounds already fought: the scorecard model's reading of each one.
    observed = (
        probabilities.pivot(on="round", index="fight_id", values="p_round")
        .select("fight_id", *[pl.col(str(r)).alias(f"p{r}") for r in range(1, MAX_ROUNDS + 1)
                              if str(r) in probabilities["round"].cast(pl.String).unique()])
    )  # fmt: skip
    joined = states.select("row", "fight_id").join(observed, on="fight_id", how="left").sort("row")
    p_rounds = np.full((count, MAX_ROUNDS), np.nan)
    for number in range(1, MAX_ROUNDS + 1):
        if f"p{number}" in joined.columns:
            p_rounds[:, number - 1] = joined[f"p{number}"].to_numpy()
    round_numbers = np.arange(1, MAX_ROUNDS + 1)
    active = round_numbers[None, :] <= scheduled[:, None]
    is_future = (round_numbers[None, :] > after[:, None]) & active
    p_rounds[~(round_numbers[None, :] <= after[:, None])] = np.nan

    # Rounds still to come: predicted scoring and finish risk.
    hazards = np.tile(np.array([1.0, 0.0, 0.0]), (count, MAX_ROUNDS, 1))
    for number in range(2, MAX_ROUNDS + 1):
        rows = np.flatnonzero(is_future[:, number - 1])
        if len(rows) == 0:
            continue
        subset = states[rows].with_columns(target_round=pl.lit(number, dtype=pl.Int32))
        anti, sym = future_features(subset)
        p_rounds[rows, number - 1] = models.future_scorer.predict(anti, sym)
        hazards[rows, number - 1] = models.hazard.predict(anti, sym)

    decision = decision_probability(p_rounds, active, models.scorer.shared)
    p_sim, distance = win_probability(hazards, decision)
    return (
        models.logistic.predict(states.drop("row"))
        .rename({"p_model": "p_logistic"})
        .with_columns(
            p_sim=pl.Series(p_sim),
            p_direct=pl.Series(models.direct.predict(*_direct_features(models.logistic, states))),
            p_decision=pl.Series(decision),
            p_distance=pl.Series(distance),
        )
    )


def apply_stack(scored: pl.DataFrame, weights: Array) -> pl.DataFrame:
    features = np.column_stack([_logit(scored[name].to_numpy()) for name in BASE_COLUMNS])
    return scored.with_columns(p_stack=pl.Series(1 / (1 + np.exp(-features @ weights))))


def refit_starts(first: date, last: date, months: int) -> list[date]:
    """Start dates of consecutive blocks of `months` months, from `first` up to `last`."""
    if months < 1:
        raise ValueError("months must be at least 1")
    starts = [first]
    while True:
        total = starts[-1].year * 12 + starts[-1].month - 1 + months
        # The first of the month, so that a block never starts on a day that does not exist.
        following = date(total // 12, total % 12 + 1, 1)
        if following > last:
            return starts
        starts.append(following)


def walk_forward(
    fights: pl.DataFrame,
    rounds: pl.DataFrame,
    judge_rounds: pl.DataFrame,
    stack_start: date,
    holdout_start: date,
    position_rounds: pl.DataFrame | None = None,
    *,
    refit_months: int | None = None,
    **boosting: Any,
) -> tuple[pl.DataFrame, pl.DataFrame, Array]:
    """Score a validation stretch and the hold-out period without training on either.

    Base models fitted before `stack_start` predict the stretch up to `holdout_start`.
    That stretch is the validation set, for choosing features. Base models are then
    refitted on everything before `holdout_start` and applied to the hold-out, stacked
    with the fixed `STACK_WEIGHTS`. Returns (validation, hold-out, weights); the
    validation frame has no stacked column.

    With `refit_months`, the hold-out is cut into blocks of that many months and the
    base models are refitted before each block on every earlier fight, as a model kept
    up to date would be.
    """
    early = fit_models(fights, rounds, judge_rounds, stack_start, position_rounds, **boosting)
    middle = fights.filter(
        (pl.col("event_date") >= stack_start) & (pl.col("event_date") < holdout_start)
    )
    validation = predict(early, middle, rounds, position_rounds)
    weights = np.array(STACK_WEIGHTS)

    holdout = fights.filter(pl.col("event_date") >= holdout_start)
    last = holdout.select(pl.col("event_date").max()).item()
    starts = [holdout_start] if refit_months is None else refit_starts(
        holdout_start, last, refit_months
    )  # fmt: skip
    parts = []
    for start, end in zip(starts, [*starts[1:], None], strict=True):
        block = holdout.filter(pl.col("event_date") >= start)
        if end is not None:
            block = block.filter(pl.col("event_date") < end)
        if block.height == 0:
            continue
        models = fit_models(fights, rounds, judge_rounds, start, position_rounds, **boosting)
        parts.append(predict(models, block, rounds, position_rounds))
    scored = apply_stack(pl.concat(parts), weights)
    return validation, scored.sort("event_date", "fight_id", "after_round"), weights
