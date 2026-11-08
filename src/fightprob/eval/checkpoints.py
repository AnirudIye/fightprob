"""Round-break checkpoints: the state of a fight that is still going after round k.

A fight that ends in round R (by finish, or by decision after the final round) yields
one checkpoint for each k = 1 .. R - 1, holding both fighters' cumulative statistics
through round k. Nothing from round k + 1 onwards is visible in a checkpoint.
"""

from __future__ import annotations

import polars as pl

# Cumulative per-fighter statistics carried into each checkpoint.
STAT_COLUMNS = (
    "kd", "sig_landed", "sig_att", "total_landed", "total_att", "td_landed", "td_att",
    "sub_att", "rev", "ctrl_s", "head_landed", "body_landed", "leg_landed",
    "distance_landed", "clinch_landed", "ground_landed",
)  # fmt: skip


def build_checkpoints(fights: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    """One row per (fight, completed round k) for fights with a winner in today's format."""
    usable = fights.filter(pl.col("outcome").is_in(["a", "b"]) & pl.col("modern_format")).select(
        "fight_id", "event_date", "outcome", "method_class", "end_round", "scheduled_rounds",
        "prior", pl.col("^((prof|anti|sym)_.*|weight_class)$"),
    )  # fmt: skip
    cumulative = (
        rounds.sort("fight_id", "side", "round")
        .with_columns(
            [
                pl.col(name).fill_null(0).cum_sum().over("fight_id", "side").alias(name)
                for name in STAT_COLUMNS
            ],
            # Rounds this fighter out-landed the opponent in, a crude scorecard proxy.
        )
        .select("fight_id", "round", "side", *STAT_COLUMNS)
    )
    side_a = cumulative.filter(pl.col("side") == "a").drop("side")
    side_b = cumulative.filter(pl.col("side") == "b").drop("side")
    wide = side_a.join(side_b, on=["fight_id", "round"], suffix="_b").rename(
        {name: f"{name}_a" for name in STAT_COLUMNS}
    )
    per_round = rounds.select("fight_id", "round", "side", "sig_landed").pivot(
        on="side", index=["fight_id", "round"], values="sig_landed"
    )
    rounds_led = (
        per_round.sort("fight_id", "round")
        .with_columns(
            rounds_led_a=(pl.col("a") > pl.col("b")).cast(pl.Int32).cum_sum().over("fight_id"),
            rounds_led_b=(pl.col("b") > pl.col("a")).cast(pl.Int32).cum_sum().over("fight_id"),
        )
        .select("fight_id", "round", "rounds_led_a", "rounds_led_b")
    )
    return (
        usable.join(wide, on="fight_id")
        .join(rounds_led, on=["fight_id", "round"])
        .filter(pl.col("round") < pl.col("end_round"))  # the fight is still going
        .rename({"round": "after_round"})
        .with_columns(a_won=pl.col("outcome") == "a")
        .sort("event_date", "fight_id", "after_round")
    )
