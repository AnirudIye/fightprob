"""First in-fight winner model: logistic regression on the prior and stat differentials.

Every feature is antisymmetric (it changes sign when the two fighters are swapped) and
there is no intercept, so the model gives P(A wins) = 1 - P(B wins) by construction and
cannot learn anything from which fighter happens to be listed first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

Array = NDArray[np.float64]

# (statistic, scale): the feature is (A's cumulative value - B's) / scale.
DIFFERENTIALS: tuple[tuple[str, float], ...] = (
    ("sig_landed", 10.0),
    ("head_landed", 10.0),
    ("total_landed", 20.0),
    ("kd", 1.0),
    ("td_landed", 1.0),
    ("sub_att", 1.0),
    ("ctrl_s", 60.0),
    ("ground_landed", 10.0),
    ("rounds_led", 1.0),
)
FEATURE_NAMES = ("prior_logit", *(name for name, _ in DIFFERENTIALS))
# Scales of the optional pre-fight context columns (years of age, inches of reach).
CONTEXT_SCALES = {"anti_age": 5.0, "anti_reach": 5.0}


def design_matrix(checkpoints: pl.DataFrame) -> Array:
    prior = pl.col("prior").clip(0.02, 0.98)
    columns = [(prior / (1 - prior)).log().alias("prior_logit")] + [
        ((pl.col(f"{name}_a") - pl.col(f"{name}_b")) / scale).alias(name)
        for name, scale in DIFFERENTIALS
    ]
    # Pre-fight context: a missing value reads as zero, "no information either way".
    columns += [
        (pl.col(name).fill_null(0.0) / CONTEXT_SCALES.get(name, 1.0)).alias(name)
        for name in sorted(checkpoints.columns)
        if name.startswith("anti_")
    ]
    matrix: Array = checkpoints.select(columns).to_numpy().astype(np.float64)
    return matrix


def fit_logistic(features: Array, labels: Array, l2: float = 1.0, iterations: int = 50) -> Array:
    """Ridge-penalised logistic regression without an intercept, by Newton's method."""
    weights = np.zeros(features.shape[1])
    penalty = l2 * np.eye(features.shape[1])
    for _ in range(iterations):
        probabilities = 1 / (1 + np.exp(-features @ weights))
        gradient = features.T @ (probabilities - labels) + l2 * weights
        curvature = (features * (probabilities * (1 - probabilities))[:, None]).T @ features
        step = np.linalg.solve(curvature + penalty, gradient)
        weights = weights - step
        if np.abs(step).max() < 1e-8:
            break
    return weights


def predict(features: Array, weights: Array) -> Array:
    probabilities: Array = 1 / (1 + np.exp(-features @ weights))
    return probabilities


@dataclass
class RoundModel:
    """One weight vector per round break (after round 1, 2, ...)."""

    weights: dict[int, Array]

    @classmethod
    def fit(cls, checkpoints: pl.DataFrame, l2: float = 1.0) -> RoundModel:
        weights = {}
        for (after_round,), group in checkpoints.group_by("after_round"):
            labels = group["a_won"].cast(pl.Float64).to_numpy()
            weights[int(str(after_round))] = fit_logistic(design_matrix(group), labels, l2)
        return cls(weights)

    def predict(self, checkpoints: pl.DataFrame) -> pl.DataFrame:
        """Return the checkpoints with a `p_model` column."""
        parts = []
        for (after_round,), group in checkpoints.group_by("after_round"):
            probabilities = predict(design_matrix(group), self.weights[int(str(after_round))])
            parts.append(group.with_columns(p_model=pl.Series(probabilities)))
        return pl.concat(parts).sort("event_date", "fight_id", "after_round")
