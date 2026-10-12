"""Closing sportsbook odds per fight, converted to vig-free probabilities."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fightprob.data.names import normalise_name, pair_key


def american_to_probability(column: str) -> pl.Expr:
    """Implied probability of American odds: -150 -> 0.6, +150 -> 0.4."""
    odds = pl.col(column).cast(pl.Float64)
    return pl.when(odds < 0).then(-odds / (-odds + 100)).otherwise(100 / (odds + 100))


def load_odds(raw_dir: Path) -> pl.DataFrame:
    raw = pl.read_csv(raw_dir / "ufc-master.csv", infer_schema=False).filter(
        pl.col("R_odds").is_not_null() & pl.col("B_odds").is_not_null()
    )
    odds = raw.select(
        event_date=pl.col("date").str.to_date("%Y-%m-%d"),
        fighter_red=pl.col("R_fighter").str.strip_chars(),
        fighter_blue=pl.col("B_fighter").str.strip_chars(),
        raw_red=american_to_probability("R_odds"),
        raw_blue=american_to_probability("B_odds"),
    ).with_columns(
        overround=pl.col("raw_red") + pl.col("raw_blue") - 1,
        # Remove the bookmaker's margin by scaling the two sides to sum to one.
        p_red=pl.col("raw_red") / (pl.col("raw_red") + pl.col("raw_blue")),
    )
    keys = [
        pair_key(red, blue)
        for red, blue in zip(odds["fighter_red"], odds["fighter_blue"], strict=True)
    ]
    return odds.with_columns(pair_key=pl.Series(keys, dtype=pl.String)).drop("raw_red", "raw_blue")


def attach_prior(fights: pl.DataFrame, odds: pl.DataFrame) -> pl.DataFrame:
    """Add `prior_a`, the vig-free pre-fight probability that fighter A wins."""
    red_names = [normalise_name(name) for name in odds["fighter_red"]]
    lookup = odds.select(
        "event_date", "pair_key", "p_red", red_key=pl.Series(red_names, dtype=pl.String)
    ).unique(subset=["event_date", "pair_key"], keep="first")
    a_names = [normalise_name(name) for name in fights["fighter_a"]]
    return (
        fights.with_columns(a_key=pl.Series(a_names, dtype=pl.String))
        .join(lookup, on=["event_date", "pair_key"], how="left")
        .with_columns(
            prior_a=pl.when(pl.col("a_key") == pl.col("red_key"))
            .then(pl.col("p_red"))
            .otherwise(1 - pl.col("p_red"))
        )
        .drop("a_key", "red_key", "p_red")
    )
