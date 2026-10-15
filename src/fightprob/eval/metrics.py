"""Accuracy and log-loss of a probability column at each checkpoint."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl


def correct(probability: str) -> pl.Expr:
    """1 for a correct pick and 0 for a wrong one; exactly 0.5 counts as half a pick.

    A NaN probability is no pick at all and stays NaN, so an accuracy over it is NaN too.
    """
    p = pl.col(probability)
    right = ((p > 0.5) == pl.col("a_won")).cast(pl.Float64)
    return pl.when(p.is_nan()).then(float("nan")).when(p == 0.5).then(0.5).otherwise(right)


def surprise(probability: str) -> pl.Expr:
    """Negative log-likelihood of the result under one prediction."""
    p = pl.col(probability).clip(1e-6, 1 - 1e-6)
    return -pl.when(pl.col("a_won")).then(p.log()).otherwise((1 - p).log())


def accuracy(probability: str) -> pl.Expr:
    """Share of correct picks; a probability of exactly 0.5 counts as half a pick."""
    return correct(probability).mean()


def log_loss(probability: str) -> pl.Expr:
    return surprise(probability).mean()


def summarise(
    scored: pl.DataFrame, columns: dict[str, str], by: str = "after_round"
) -> pl.DataFrame:
    """One row per checkpoint: accuracy and log-loss for each named probability column."""
    aggregations = {"fights": pl.len()}
    for label, column in columns.items():
        aggregations[f"{label}_acc"] = accuracy(column)
        aggregations[f"{label}_logloss"] = log_loss(column)
    return scored.group_by(by).agg(**aggregations).sort(by)


def bootstrap_gap(
    scored: pl.DataFrame,
    first: str,
    second: str,
    metric: Callable[[str], pl.Expr],
    *,
    draws: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of `metric(first) - metric(second)` over checkpoints, with a 95% interval.

    `metric` scores one row (`correct` or `surprise`). Whole fights are resampled, since
    the checkpoints of one fight are not independent.
    """
    per_fight = scored.group_by("fight_id", maintain_order=True).agg(
        gap=(metric(first) - metric(second)).sum(), rows=pl.len()
    )
    gap = per_fight["gap"].to_numpy()
    rows = per_fight["rows"].to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(gap), size=(draws, len(gap)))
    resampled = gap[picks].sum(axis=1) / rows[picks].sum(axis=1)
    low, high = np.quantile(resampled, [0.025, 0.975])
    return float(gap.sum() / rows.sum()), float(low), float(high)
