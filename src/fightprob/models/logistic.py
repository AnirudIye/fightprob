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


# From this round break on the fights are too few for a fit of their own.
LAST_BREAK = 3


def _share(name: str, floor: float) -> pl.Expr:
    """A's lead as a share of both fighters' total: it saturates where a difference does not."""
    a, b = pl.col(f"{name}_a"), pl.col(f"{name}_b")
    return (a - b) / (a + b + floor)


def evidence_matrix(checkpoints: pl.DataFrame) -> Array:
    """The prior's log-odds, then what the rounds so far add to them. All antisymmetric."""
    prior = pl.col("prior").clip(0.02, 0.98)
    card = pl.col("card_lead")
    rounds_left = (pl.col("scheduled_rounds") - pl.col("after_round")).cast(pl.Float64)
    five_rounds = (pl.col("scheduled_rounds") == 5).cast(pl.Float64)
    # A table without weight classes reads as neither heavy nor women's.
    division = (
        pl.col("weight_class") if "weight_class" in checkpoints.columns else pl.lit(None, pl.String)
    )
    # Light heavyweight and up: "Heavy" also matches Light Heavyweight and Super Heavyweight.
    heavier = division.str.contains("Heavy").fill_null(False).cast(pl.Float64)
    women = division.str.contains("(?i)women").fill_null(False).cast(pl.Float64)
    pace = (pl.col("sig_landed_a") + pl.col("sig_landed_b")) / (60.0 * pl.col("after_round"))
    body = _share("body_landed", 3.0)
    sig = _share("sig_landed", 10.0)
    frame = checkpoints.select(
        prior_logit=(prior / (1 - prior)).log(),
        card=card,
        last_round=pl.col("last_round_lead"),
        kd=(pl.col("kd_a") - pl.col("kd_b")).clip(-2, 2),
        sig=sig,
        head=_share("head_landed", 6.0),
        total=_share("total_landed", 10.0),
        ctrl=_share("ctrl_s", 60.0),
        td=_share("td_landed", 1.0),
        sub=(pl.col("sub_att_a") - pl.col("sub_att_b")).clip(-3, 3) / 2,
        last_kd=(pl.col("last_kd_a") - pl.col("last_kd_b")).clip(-1, 1),
        last_sig=_share("last_sig_landed", 5.0),
        last_ctrl=_share("last_ctrl_s", 30.0),
        sig_diff=(pl.col("sig_landed_a") - pl.col("sig_landed_b")) / 20,
        # Divided by their spread on past fights, so that the ridge treats them alike.
        body=body / 0.35,
        body_left=body * rounds_left / 0.66,
        ground=_share("ground_landed", 3.0) / 0.42,
        card_five=card * five_rounds / 0.58,
        card_pace=card * pace / 0.64,
        card_women=card * women / 0.35,
        sig_heavier=sig * heavier / 0.105,
        # Finish risk caps what a big card lead is worth, and a lopsided card outweighs the prior.
        card_bend=card * card.abs() / 2,
        prior_card=(prior / (1 - prior)).log() * card.abs() / 2,
    )
    matrix: Array = frame.to_numpy().astype(np.float64)
    return matrix


@dataclass
class EvidenceModel:
    """Updating from the prior: one ridge logistic on `evidence_matrix` per round break."""

    weights: dict[int, Array]

    @classmethod
    def fit(cls, checkpoints: pl.DataFrame, l2: float = 3.0) -> EvidenceModel:
        breaks = np.minimum(checkpoints["after_round"].to_numpy(), LAST_BREAK)
        features = evidence_matrix(checkpoints)
        labels = checkpoints["a_won"].cast(pl.Float64).to_numpy()
        return cls(
            {
                int(number): fit_logistic(features[breaks == number], labels[breaks == number], l2)
                for number in np.unique(breaks)
            }
        )

    def predict(self, checkpoints: pl.DataFrame) -> pl.DataFrame:
        """Return the checkpoints, in their order, with a `p_model` column."""
        breaks = np.minimum(checkpoints["after_round"].to_numpy(), LAST_BREAK)
        features = evidence_matrix(checkpoints)
        probabilities = np.empty(len(breaks))
        for number in np.unique(breaks):
            rows = breaks == number
            probabilities[rows] = predict(features[rows], self.weights[int(number)])
        return checkpoints.with_columns(p_model=pl.Series(probabilities))
