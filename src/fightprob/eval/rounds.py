"""The model's chance a fight ends before a given round, against Kalshi's round-of-finish market.

Kalshi's "Round of Finish" contracts (`KXUFCROUNDS`) pay a dollar if the fight "ends before
round k". After round j the contracts still open are those with k of at least j + 2, and
the model's answer is a finish in rounds j + 1 to k - 1, from the same finish risk per round
that `models.winner.predict` combines into its winner probability. That risk is rebuilt
here from the fitted models rather than read out of `predict`, which stays as it is.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from fightprob.models.state import checkpoint_states, future_features
from fightprob.models.winner import MAX_ROUNDS, WinnerModels, round_probabilities

SERIES = "KXUFCROUNDS"


def link_markets(markets: pl.DataFrame, kalshi_fights: pl.DataFrame) -> pl.DataFrame:
    """Each round-of-finish market with its fight and its round k, by the event code."""
    code = pl.col("event_ticker").str.replace(r"^[A-Z]+-", "")
    fights = kalshi_fights.select("fight_id", code=code)
    return (
        markets.select(
            "ticker", code=code, k=pl.col("ticker").str.extract(r"-(\d)$").cast(pl.Int32)
        )
        .drop_nulls("k")
        .join(fights, on="code")
        .select("ticker", "fight_id", "k")
    )


def ends_before(finish: np.ndarray, after: np.ndarray, k: int) -> np.ndarray:
    """P(a finish in rounds after + 1 .. k - 1) from each round's finish risk.

    `finish[n, r - 1]` is the chance of a finish in round r given the fight reaches it, for
    checkpoint n taken after round `after[n]`.
    """
    survive = np.ones(len(after))
    for number in range(1, k):
        live = number > after
        survive = np.where(live, survive * (1 - finish[:, number - 1]), survive)
    result: np.ndarray = 1 - survive
    return result


def finish_risks(models: WinnerModels, fights: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    """Per round-break checkpoint of `fights`: `ends_before_<k>` for k = 3 .. 5, the model's
    chance the fight is finished before round k (null where round k is not scheduled). Only
    checkpoints after round k - 2 or earlier have an open contract on it."""
    probabilities = round_probabilities(models.scorer, fights, rounds)
    states = checkpoint_states(fights, rounds, probabilities, None).filter(
        pl.col("prior").is_not_null()
    )
    after = states["after_round"].to_numpy()
    scheduled = states["scheduled_rounds"].to_numpy()
    finish = np.zeros((states.height, MAX_ROUNDS))
    for number in range(2, MAX_ROUNDS + 1):
        rows = np.flatnonzero((number > after) & (number <= scheduled))
        if len(rows):
            subset = states[rows].with_columns(target_round=pl.lit(number, dtype=pl.Int32))
            finish[rows, number - 1] = 1 - models.hazard.predict(*future_features(subset))[:, 0]
    columns = {
        f"ends_before_{k}": pl.Series(
            np.where(scheduled >= k, ends_before(finish, after, k), np.nan)
        ).fill_nan(None)
        for k in range(3, MAX_ROUNDS + 1)
    }
    return states.select("fight_id", "event_date", "after_round").with_columns(**columns)
