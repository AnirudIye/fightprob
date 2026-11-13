"""The winner model taken apart: which of its base models carries the accuracy.

The stack is a no-intercept logistic regression on the base models' log-odds, fitted on the
validation stretch. Here it is refitted on that stretch for every non-empty set of the base
models (one model alone is that model recalibrated) and scored on the hold-out, each set
against the full stack, paired by fight.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.eval.metrics import accuracy, bootstrap_gap, correct, log_loss, surprise
from fightprob.models.logistic import fit_logistic

Array = NDArray[np.float64]


def _logit(probability: Array) -> Array:
    clipped = np.clip(probability, 1e-4, 1 - 1e-4)  # as the stack itself clips
    return np.log(clipped / (1 - clipped))


def stacked(
    validation: pl.DataFrame, holdout: pl.DataFrame, columns: Sequence[str]
) -> tuple[Array, Array]:
    """The stack's weights for these base models, fitted on validation, and its hold-out
    probabilities."""
    fitted = np.column_stack([_logit(validation[name].to_numpy()) for name in columns])
    weights = fit_logistic(fitted, validation["a_won"].cast(pl.Float64).to_numpy())
    scored = np.column_stack([_logit(holdout[name].to_numpy()) for name in columns])
    return weights, 1 / (1 + np.exp(-scored @ weights))


def ablate(
    validation: pl.DataFrame,
    holdout: pl.DataFrame,
    names: dict[str, str],
    against: str | None = None,
) -> pl.DataFrame:
    """One row per set of base models (columns of `names`, largest set first): its weights,
    hold-out accuracy and log-loss, and each against a reference with a 95% interval from
    resampling fights. The reference is the column `against` of the hold-out (a model whose
    weights were fixed, not fitted here), or by default the fitted stack of the full set."""
    columns = list(names)
    sets = [kept for size in range(len(columns), 0, -1) for kept in combinations(columns, size)]
    scored = holdout
    found = []
    for index, kept in enumerate(sets):
        weights, probability = stacked(validation, holdout, kept)
        scored = scored.with_columns(pl.Series(f"set_{index}", probability))
        found.append((kept, f"set_{index}", weights))
    full = against or found[0][1]
    rows = []
    for kept, column, weights in found:
        gap_acc, low_acc, high_acc = bootstrap_gap(scored, column, full, correct)
        gap_ll, low_ll, high_ll = bootstrap_gap(scored, column, full, surprise)
        rows.append(
            {
                "models": " + ".join(names[name] for name in kept),
                "weights": ", ".join(f"{w:.2f}" for w in weights),
                "accuracy": scored.select(accuracy(column)).item(),
                "log_loss": scored.select(log_loss(column)).item(),
                "accuracy_vs_stack": gap_acc,
                "accuracy_low": low_acc,
                "accuracy_high": high_acc,
                "log_loss_vs_stack": gap_ll,
                "log_loss_low": low_ll,
                "log_loss_high": high_ll,
            }
        )
    return pl.DataFrame(rows)
