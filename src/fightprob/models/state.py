"""Feature blocks describing a fight at a round break.

Everything here is computed from rounds already completed at the checkpoint.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.data.profiles import PROFILE_COLUMNS
from fightprob.eval.checkpoints import STAT_COLUMNS, build_checkpoints
from fightprob.models.round_score import ATTEMPTS, round_pairs

Array = NDArray[np.float64]

LAST_ROUND_STATS = ("sig_landed", "head_landed", "total_landed", "kd", "td_landed", "ctrl_s")
# Antisymmetric columns of `state_features` along which P(A wins) may only rise: the prior, the
# statistics but for attempts, and the scorecard. Optional columns after those stay free.
STATE_RISING = tuple(
    sorted(
        set(range(len(STAT_COLUMNS) + len(LAST_ROUND_STATS) + 4))
        - {1 + STAT_COLUMNS.index(name) for name in ATTEMPTS}
    )
)

# Position-time statistics from the live feed, in seconds, summed over completed rounds.
POSITION_STATS = (
    "back_control_s", "mount_control_s", "side_control_s", "half_guard_control_s",
    "guard_control_s", "clinch_control_s", "ground_control_s",
)  # fmt: skip
PROFILE_SUMS = ("fights", "finish_win_rate", "finished_rate", "decision_rate")


def as_features(frame: pl.DataFrame) -> Array:
    """Convert to a float matrix, rounded to nine decimals.

    Rounding removes last-bit floating-point noise. Without it, a value and its mirror
    image can differ in the sixteenth digit, show up as two distinct values, and let a
    tree split between them, which breaks the exact symmetry between the two fighters.
    """
    matrix: Array = np.round(frame.to_numpy().astype(np.float64), 9)
    return matrix


def _position_totals(position_rounds: pl.DataFrame) -> pl.DataFrame:
    """Cumulative position-time statistics per fighter, one row per fight and round."""
    running = position_rounds.sort("fight_id", "side", "round").select(
        "fight_id",
        "side",
        pl.col("round").cast(pl.Int32).alias("after_round"),
        *[
            pl.col(name).fill_null(0).cum_sum().over("fight_id", "side").alias(name)
            for name in POSITION_STATS
        ],
    )
    side_a = running.filter(pl.col("side") == "a").drop("side")
    side_b = running.filter(pl.col("side") == "b").drop("side")
    return side_a.join(side_b, on=["fight_id", "after_round"], suffix="_b").rename(
        {name: f"{name}_a" for name in POSITION_STATS}
    )


def checkpoint_states(
    fights: pl.DataFrame,
    rounds: pl.DataFrame,
    round_probabilities: pl.DataFrame,
    position_rounds: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Checkpoints plus the latest round's statistics and the estimated scorecard so far.

    `round_probabilities` has one row per fight-round with `p_round`, the scorecard
    model's probability that a judge gave that round to fighter A. Fighter profiles
    (`prof_*` columns on the fights), pre-fight context (`anti_*` and `sym_*` columns)
    and position-time statistics are carried along when supplied; fights without them
    get nulls, which the boosted models accept.
    """
    pairs = round_pairs(rounds)
    last = pairs.select(
        "fight_id",
        pl.col("round").alias("after_round"),
        *[pl.col(f"{name}_{side}").alias(f"last_{name}_{side}")
          for name in LAST_ROUND_STATS for side in ("a", "b")],
    )  # fmt: skip
    card = (
        round_probabilities.sort("fight_id", "round")
        .with_columns(
            # Expected lead in rounds on one judge's card: +1 per round for A, -1 for B.
            card_lead=(2 * pl.col("p_round") - 1).cum_sum().over("fight_id"),
            last_round_lead=2 * pl.col("p_round") - 1,
        )
        .select("fight_id", pl.col("round").alias("after_round"), "card_lead", "last_round_lead")
    )
    states = (
        build_checkpoints(fights, rounds)
        .join(last, on=["fight_id", "after_round"], how="left")
        .join(card, on=["fight_id", "after_round"], how="left")
    )
    if position_rounds is not None:
        states = states.join(
            _position_totals(position_rounds), on=["fight_id", "after_round"], how="left"
        )
    return states.sort("event_date", "fight_id", "after_round")


def state_features(states: pl.DataFrame) -> tuple[Array, Array]:
    """Antisymmetric and symmetric feature blocks for rows of `checkpoint_states`."""
    prior = pl.col("prior").fill_null(0.5).clip(0.02, 0.98)
    profile_names = [name for name in PROFILE_COLUMNS if f"prof_{name}_a" in states.columns]
    position_names = [name for name in POSITION_STATS if f"{name}_a" in states.columns]
    # Pre-fight context attached to the fights (see `fightprob.data.context`).
    extra_anti = sorted(name for name in states.columns if name.startswith("anti_"))
    extra_sym = sorted(name for name in states.columns if name.startswith("sym_"))

    def difference(prefix: str, name: str) -> pl.Expr:
        return (pl.col(f"{prefix}{name}_a") - pl.col(f"{prefix}{name}_b")).alias(f"{prefix}{name}")

    def total(prefix: str, name: str) -> pl.Expr:
        return (pl.col(f"{prefix}{name}_a") + pl.col(f"{prefix}{name}_b")).alias(
            f"{prefix}{name}_both"
        )

    anti = states.select(
        (prior / (1 - prior)).log().alias("prior_logit"),
        *[difference("", name) for name in STAT_COLUMNS],
        difference("", "rounds_led"),
        *[difference("last_", name) for name in LAST_ROUND_STATS],
        "card_lead",
        "last_round_lead",
        *[difference("prof_", name) for name in profile_names],
        *[difference("", name) for name in position_names],
        *extra_anti,
    )
    sym = states.select(
        pl.col("after_round"),
        pl.col("scheduled_rounds"),
        *[total("", name) for name in ("sig_landed", "kd", "td_landed", "ctrl_s", "sub_att")],
        *[total("prof_", name) for name in PROFILE_SUMS if name in profile_names],
        *[total("", name) for name in position_names if name == "ground_control_s"],
        *extra_sym,
    )
    return as_features(anti), as_features(sym)


def future_rounds(states: pl.DataFrame, max_rounds: int = 5) -> pl.DataFrame:
    """One row per checkpoint per round still to come: (fight, after_round, target_round)."""
    targets = pl.DataFrame(
        {"target_round": list(range(2, max_rounds + 1))}, schema={"target_round": pl.Int32}
    )
    return (
        states.join(targets, how="cross")
        .filter(
            (pl.col("target_round") > pl.col("after_round"))
            & (pl.col("target_round") <= pl.col("scheduled_rounds"))
        )
        .sort("event_date", "fight_id", "after_round", "target_round")
    )


def future_features(rows: pl.DataFrame) -> tuple[Array, Array]:
    """State features plus which future round is being asked about."""
    anti, sym = state_features(rows)
    ahead = rows.select(
        pl.col("target_round"), (pl.col("target_round") - pl.col("after_round")).alias("ahead")
    ).to_numpy()
    return anti, np.hstack([sym, ahead.astype(np.float64)])
