"""Scorecard model: how a judge scores one round, given that round's statistics.

Judges' scores are hidden until the fight ends, so during a fight the model estimates
them from the stat sheet. A second number, `shared`, captures how often all three judges
move together beyond what the statistics explain (damage and other things the stat
sheet misses): with that probability the three judges share one draw, otherwise each
draws independently. That keeps each judge's probability calibrated while matching how
often real rounds are scored unanimously.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.models.antisym import AntisymmetricBinary

Array = NDArray[np.float64]

ROUND_STATS = (
    "kd", "sig_landed", "sig_att", "total_landed", "total_att", "td_landed", "td_att",
    "sub_att", "rev", "ctrl_s", "head_landed", "body_landed", "leg_landed",
    "distance_landed", "clinch_landed", "ground_landed",
)  # fmt: skip
# Throwing more can mean winning or chasing; landing and controlling more can only help.
ATTEMPTS = ("sig_att", "total_att", "td_att")
# Antisymmetric columns of `round_features` along which a judge can only lean further to A.
ROUND_RISING = tuple(
    column
    for column in range(len(ROUND_STATS) + 5)
    if column >= len(ROUND_STATS) or ROUND_STATS[column] not in ATTEMPTS
)


def round_pairs(rounds: pl.DataFrame) -> pl.DataFrame:
    """One row per fight-round with both fighters' statistics for that round only."""
    stats = rounds.select("fight_id", "round", "side", *ROUND_STATS).with_columns(
        [pl.col(name).fill_null(0) for name in ROUND_STATS]
    )
    side_a = stats.filter(pl.col("side") == "a").drop("side")
    side_b = stats.filter(pl.col("side") == "b").drop("side")
    return side_a.join(side_b, on=["fight_id", "round"], suffix="_b").rename(
        {name: f"{name}_a" for name in ROUND_STATS}
    )


def _relative(name: str, floor: float) -> pl.Expr:
    a, b = pl.col(f"{name}_a"), pl.col(f"{name}_b")
    return ((a - b) / (a + b + floor)).alias(f"rel_{name}")


def round_features(pairs: pl.DataFrame) -> tuple[Array, Array]:
    """Antisymmetric and symmetric feature blocks for rows of `round_pairs` plus `prior`."""
    prior = pl.col("prior").fill_null(0.5).clip(0.02, 0.98)
    anti = pairs.select(
        *[(pl.col(f"{name}_a") - pl.col(f"{name}_b")).alias(name) for name in ROUND_STATS],
        _relative("sig_landed", 5.0),
        _relative("total_landed", 5.0),
        _relative("head_landed", 3.0),
        _relative("ctrl_s", 30.0),
        (prior / (1 - prior)).log().alias("prior_logit"),  # judges lean to the favourite
    )
    sym = pairs.select(
        (pl.col("sig_landed_a") + pl.col("sig_landed_b")).alias("sig_both"),
        (pl.col("ctrl_s_a") + pl.col("ctrl_s_b")).alias("ctrl_both"),
        (pl.col("kd_a") + pl.col("kd_b")).alias("kd_both"),
        pl.col("round").alias("round"),
    )
    # Rounded to remove last-bit noise; see `fightprob.models.state.as_features`.
    return (
        np.round(anti.to_numpy().astype(np.float64), 9),
        np.round(sym.to_numpy().astype(np.float64), 9),
    )


def judge_rows(
    judge_rounds: pl.DataFrame, pairs: pl.DataFrame, fights: pl.DataFrame
) -> pl.DataFrame:
    """One row per judge per completed round, with the round's statistics attached.

    Rounds a judge scored level are dropped, as is the unfinished final round of a fight
    that ended inside the distance.
    """
    context = fights.select("fight_id", "event_date", "prior", "end_round", "method_class")
    return (
        judge_rounds.join(pairs, on=["fight_id", "round"])
        .join(context, on="fight_id")
        .filter(pl.col("score_a") != pl.col("score_b"))
        .filter((pl.col("method_class") == "decision") | (pl.col("round") < pl.col("end_round")))
        .with_columns(for_a=pl.col("score_a") > pl.col("score_b"))
        .sort("event_date", "fight_id", "round", "judge_id")
    )


@dataclass
class RoundScorer:
    model: AntisymmetricBinary = field(default_factory=AntisymmetricBinary)
    shared: float = 0.0  # probability that the three judges share a single draw

    def fit(self, rows: pl.DataFrame) -> RoundScorer:
        anti, sym = round_features(rows)
        self.model.fit(anti, sym, rows["for_a"].cast(pl.Float64).to_numpy())
        self.shared = self._fit_shared(rows)
        return self

    def predict(self, pairs: pl.DataFrame) -> Array:
        """P(one judge scores the round for fighter A)."""
        return self.model.predict(*round_features(pairs))

    def _fit_shared(self, rows: pl.DataFrame) -> float:
        """Match the observed share of unanimous rounds, among rounds with three scores."""
        scored = rows.with_columns(p=pl.Series(self.predict(rows)))
        per_round = (
            scored.group_by("fight_id", "round")
            .agg(judges=pl.len(), for_a=pl.col("for_a").sum(), p=pl.col("p").first())
            .filter(pl.col("judges") == 3)
        )
        if per_round.height == 0:
            return 0.0
        p = per_round["p"].to_numpy()
        observed = float(np.isin(per_round["for_a"].to_numpy(), [0, 3]).mean())
        independent = float(np.mean(p**3 + (1 - p) ** 3))
        return float(np.clip((observed - independent) / (1 - independent), 0.0, 1.0))
