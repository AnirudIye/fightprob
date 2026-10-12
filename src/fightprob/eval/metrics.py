"""Accuracy and log-loss of a probability column at each checkpoint."""

from __future__ import annotations

import polars as pl


def accuracy(probability: str) -> pl.Expr:
    """Share of correct picks; a probability of exactly 0.5 counts as half a pick."""
    p = pl.col(probability)
    correct = (p > 0.5) == pl.col("a_won")
    return pl.when(p == 0.5).then(0.5).otherwise(correct.cast(pl.Float64)).mean()


def log_loss(probability: str) -> pl.Expr:
    p = pl.col(probability).clip(1e-6, 1 - 1e-6)
    return -pl.when(pl.col("a_won")).then(p.log()).otherwise((1 - p).log()).mean()


def summarise(
    scored: pl.DataFrame, columns: dict[str, str], by: str = "after_round"
) -> pl.DataFrame:
    """One row per checkpoint: accuracy and log-loss for each named probability column."""
    aggregations = {"fights": pl.len()}
    for label, column in columns.items():
        aggregations[f"{label}_acc"] = accuracy(column)
        aggregations[f"{label}_logloss"] = log_loss(column)
    return scored.group_by(by).agg(**aggregations).sort(by)
