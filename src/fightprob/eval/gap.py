"""Does a round-level signal predict a target for fights left out?

The target is usually the gap between the market's log-odds and the model's at a round break. A
signal that predicts it for fights the fit never saw carries something the model lacks.
"""

import hashlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

STRENGTHS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)


def _fold(groups: NDArray[Any], folds: int, salt: str = "") -> NDArray[np.int_]:
    """Each group's fold, from a hash of its name: the same on every machine and in every run."""
    return np.array(
        [int(hashlib.sha256(f"{salt}{g}".encode()).hexdigest(), 16) % folds for g in groups]
    )


def _ridge(x: Array, y: Array, strength: float) -> Array:
    weights: Array = np.linalg.solve(x.T @ x + strength * np.eye(x.shape[1]), x.T @ y)
    return weights


def _strength(x: Array, y: Array, fold: NDArray[np.int_]) -> float:
    """The ridge strength with the smallest squared error on the inner folds left out."""
    errors = []
    for strength in STRENGTHS:
        error = 0.0
        for i in np.unique(fold):
            out = fold == i
            error += float(((y[out] - x[out] @ _ridge(x[~out], y[~out], strength)) ** 2).sum())
        errors.append(error)
    return STRENGTHS[int(np.argmin(errors))]


def explains(
    features: Array,
    target: Array,
    groups: NDArray[Any],
    *,
    folds: int = 5,
    draws: int = 2000,
) -> dict[str, float]:
    """How well a ridge on `features` predicts `target` for groups (fights) it was not fitted on.

    Each fold's rows are predicted by a ridge with no intercept, fitted on the other folds with
    columns divided by their root mean square there and a strength picked by an inner split of
    the same kind. Returns the correlation between those predictions and the target, its 95%
    interval from resampling groups (seed 0), the share of the target's sum of squares the
    predictions remove, and the counts of rows and groups.
    """
    names = np.unique(groups)
    if len(names) < 2 * folds:
        raise ValueError(f"{len(names)} fights are too few for {folds} folds")
    outer, inner = _fold(groups, folds), _fold(groups, 5, "inner:")
    predicted = np.zeros(len(target))
    for i in np.unique(outer):
        out = outer == i
        scale = np.sqrt((features[~out] ** 2).mean(axis=0))
        scale[scale == 0] = 1.0
        x, y = features[~out] / scale, target[~out]
        predicted[out] = (features[out] / scale) @ _ridge(x, y, _strength(x, y, inner[~out]))

    # Per group: count and the sums a correlation is made of, so that groups can be resampled.
    index = np.unique(groups, return_inverse=True)[1]
    parts = [np.ones(len(target)), predicted, target, predicted**2, target**2, predicted * target]
    sums = np.column_stack([np.bincount(index, weights=part) for part in parts])

    def correlation(total: Array) -> Array:
        n, p, t, pp, tt, pt = np.moveaxis(total, -1, 0)
        spread = (n * pp - p**2) * (n * tt - t**2)
        value: Array = np.where(
            spread > 0, (n * pt - p * t) / np.sqrt(np.maximum(spread, 1e-300)), 0
        )
        return value

    picks = np.random.default_rng(0).integers(len(names), size=(draws, len(names)))
    low, high = np.quantile(correlation(sums[picks].sum(axis=1)), [0.025, 0.975])
    return {
        "correlation": float(correlation(sums.sum(axis=0))),
        "low": float(low),
        "high": float(high),
        "explained": float(1 - ((target - predicted) ** 2).sum() / (target**2).sum()),
        "rows": float(len(target)),
        "groups": float(len(names)),
    }
