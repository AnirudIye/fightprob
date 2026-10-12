"""Baselines every model must beat, scored at round-break checkpoints.

Each baseline returns the probability that fighter A wins: above 0.5 picks A, below
picks B, and exactly 0.5 is a coin flip that scores half a correct pick.
"""

from __future__ import annotations

import polars as pl


def prefight_favourite() -> pl.Expr:
    """The pre-fight market favourite, ignoring everything that happened in the fight."""
    return pl.col("prior").fill_null(0.5)


def _leader(a: str, b: str) -> pl.Expr:
    return (
        pl.when(pl.col(a) > pl.col(b))
        .then(1.0)
        .when(pl.col(a) < pl.col(b))
        .then(0.0)
        .otherwise(0.5)
    )


def strike_leader() -> pl.Expr:
    """Whoever has landed more significant strikes so far; total strikes break a tie."""
    by_sig = _leader("sig_landed_a", "sig_landed_b")
    return (
        pl.when(by_sig != 0.5).then(by_sig).otherwise(_leader("total_landed_a", "total_landed_b"))
    )


def rounds_leader() -> pl.Expr:
    """Whoever out-landed the opponent in more rounds; falls back to the strike leader."""
    by_rounds = _leader("rounds_led_a", "rounds_led_b")
    return pl.when(by_rounds != 0.5).then(by_rounds).otherwise(strike_leader())


BASELINES = {
    "prefight_favourite": prefight_favourite,
    "strike_leader": strike_leader,
    "rounds_leader": rounds_leader,
}


def score(checkpoints: pl.DataFrame, by: str = "after_round") -> pl.DataFrame:
    """Accuracy of each baseline per checkpoint: share of correct winner picks."""
    truth = pl.col("a_won").cast(pl.Float64)
    scored = checkpoints.with_columns(
        [
            # 1 for a correct pick, 0 for a wrong one, 0.5 for a coin flip.
            pl.when(make() == 0.5)
            .then(0.5)
            .otherwise(((make() > 0.5).cast(pl.Float64) == truth).cast(pl.Float64))
            .alias(name)
            for name, make in BASELINES.items()
        ]
    )
    return (
        scored.group_by(by)
        .agg(fights=pl.len(), **{name: pl.col(name).mean() for name in BASELINES})
        .sort(by)
    )
