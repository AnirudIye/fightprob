"""Fighter profiles as of each fight: what a fighter's earlier fights say about them.

Every number for a fight is computed only from that fighter's fights on earlier dates,
so nothing about the fight itself, or anything after it, can leak in.
"""

from __future__ import annotations

import polars as pl

# Pseudo-fights of an average fighter blended into each rate, so that a debutant's rates
# sit at the average and a veteran's are their own.
PRIOR_FIGHTS = 3.0

PROFILE_COLUMNS = (
    "fights", "win_rate", "finish_win_rate", "finished_rate", "decision_rate",
    "sig_margin_per_round", "late_sig_margin", "kd_margin_per_fight", "td_per_round",
    "ctrl_share", "five_round_fights", "days_since_last",
)  # fmt: skip


def _fighter_fights(fights: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    """One row per fighter per fight, with that fight's totals for and against."""
    per_side = rounds.group_by("fight_id", "side").agg(
        rounds_fought=pl.len(),
        sig=pl.col("sig_landed").sum(),
        kd=pl.col("kd").sum(),
        td=pl.col("td_landed").sum(),
        ctrl=pl.col("ctrl_s").fill_null(0).sum(),
        late_sig=pl.col("sig_landed").filter(pl.col("round") >= 3).sum(),
        late_rounds=(pl.col("round") >= 3).sum(),
    )
    other = per_side.with_columns(
        side=pl.when(pl.col("side") == "a").then(pl.lit("b")).otherwise(pl.lit("a"))
    ).select(
        "fight_id", "side", sig_against="sig", kd_against="kd", ctrl_against="ctrl",
        late_sig_against="late_sig",
    )  # fmt: skip
    totals = per_side.join(other, on=["fight_id", "side"])
    base = fights.select(
        "fight_id", "event_date", "outcome", "method_class", "scheduled_rounds",
        "fighter_a", "fighter_b",
    )  # fmt: skip
    sides = pl.concat(
        [
            base.select(
                "fight_id", "event_date", "method_class", "scheduled_rounds",
                side=pl.lit("a"), fighter="fighter_a", won=pl.col("outcome") == "a",
                lost=pl.col("outcome") == "b",
            ),
            base.select(
                "fight_id", "event_date", "method_class", "scheduled_rounds",
                side=pl.lit("b"), fighter="fighter_b", won=pl.col("outcome") == "b",
                lost=pl.col("outcome") == "a",
            ),
        ]
    )  # fmt: skip
    finish = pl.col("method_class").is_in(["ko_tko", "submission"])
    return sides.join(totals, on=["fight_id", "side"], how="left").with_columns(
        won_by_finish=pl.col("won") & finish,
        was_finished=pl.col("lost") & finish,
        went_distance=pl.col("method_class") == "decision",
        five_rounder=pl.col("scheduled_rounds") == 5,
    )


def fighter_profiles(fights: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    """One row per fight per side: the profile of that fighter going into the fight."""
    long = _fighter_fights(fights, rounds).with_columns(one=pl.lit(1))
    summed = (
        "one", "won", "won_by_finish", "was_finished", "went_distance", "five_rounder",
        "rounds_fought", "sig", "sig_against", "kd", "kd_against", "td", "ctrl", "ctrl_against",
        "late_sig", "late_sig_against", "late_rounds",
    )  # fmt: skip
    # Two bouts on one date (old tournaments) must not see each other, so totals are
    # accumulated per date first and each fight reads the total up to the previous date.
    daily = (
        long.group_by("fighter", "event_date")
        .agg([pl.col(name).cast(pl.Float64).fill_null(0).sum() for name in summed])
        .sort("fighter", "event_date")
        .with_columns(
            [
                (pl.col(name).cum_sum().over("fighter") - pl.col(name)).alias(f"past_{name}")
                for name in summed
            ],
            previous_date=pl.col("event_date").shift(1).over("fighter"),
        )
    )
    past = long.select("fight_id", "side", "fighter", "event_date").join(
        daily.select("fighter", "event_date", "previous_date", pl.col("^past_.*$")),
        on=["fighter", "event_date"],
    )

    # The average fighter is also taken from earlier dates only. On the first date there is
    # no earlier fight, so the rates are null.
    averaged = ("won", "won_by_finish", "was_finished", "went_distance")
    population = (
        long.group_by("event_date")
        .agg(pl.len().alias("sides"), *[pl.col(name).cast(pl.Float64).sum() for name in averaged])
        .sort("event_date")
        .select(
            "event_date",
            *[
                (
                    (pl.col(name).cum_sum() - pl.col(name))
                    / (pl.col("sides").cum_sum() - pl.col("sides"))
                )
                .fill_nan(None)
                .alias(f"average_{name}")
                for name in averaged
            ],
        )
    )
    past = past.join(population, on="event_date")

    n = pl.col("past_one")

    def rate(column: str) -> pl.Expr:
        average = pl.col(f"average_{column}")
        return (pl.col(f"past_{column}") + PRIOR_FIGHTS * average) / (n + PRIOR_FIGHTS)

    rounds_seen = pl.col("past_rounds_fought")
    late_rounds = pl.col("past_late_rounds")
    return past.select(
        "fight_id",
        "side",
        fights=n,
        win_rate=rate("won"),
        finish_win_rate=rate("won_by_finish"),
        finished_rate=rate("was_finished"),
        decision_rate=rate("went_distance"),
        sig_margin_per_round=(pl.col("past_sig") - pl.col("past_sig_against")) / (rounds_seen + 3),
        # Strike margin in rounds three onwards: positive for fighters who finish strong.
        late_sig_margin=(pl.col("past_late_sig") - pl.col("past_late_sig_against"))
        / (late_rounds + 3),
        kd_margin_per_fight=(pl.col("past_kd") - pl.col("past_kd_against")) / (n + PRIOR_FIGHTS),
        td_per_round=pl.col("past_td") / (rounds_seen + 3),
        ctrl_share=(pl.col("past_ctrl") + 30)
        / (pl.col("past_ctrl") + pl.col("past_ctrl_against") + 60),
        five_round_fights=pl.col("past_five_rounder"),
        days_since_last=(pl.col("event_date") - pl.col("previous_date")).dt.total_days(),
    )


def attach_profiles(fights: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    """Add `prof_<name>_a` and `prof_<name>_b` columns to the fights."""
    profiles = fighter_profiles(fights, rounds)
    result = fights
    for side in ("a", "b"):
        renamed = profiles.filter(pl.col("side") == side).select(
            "fight_id", *[pl.col(name).alias(f"prof_{name}_{side}") for name in PROFILE_COLUMNS]
        )
        result = result.join(renamed, on="fight_id", how="left")
    return result
