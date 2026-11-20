"""Moments inside rounds, from the feed's timestamped action log.

The round-break model reads a fight once a round. Between breaks the feed logs knockdowns,
takedowns, submission attempts and reversals as they happen, so a model can move inside the
round. `moments` lays a grid over every round and counts, at each point, what each fighter has
done so far in that round. `InRound` starts from the round-break model's last reading and moves
it with what has happened since.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.models.antisym import AntisymmetricBinary
from fightprob.models.winner import walk_forward

Array = NDArray[np.float64]

ROUND_S = 300
FINISH_S = 60  # `finish_next_60` looks this far ahead
NO_KNOCKDOWN = 300.0  # `since_kd_*` for a fighter with no knockdown yet in the round
COUNTED = {"knockdown": "kd", "takedown": "td", "submission_attempt": "sub", "reversal": "rev"}
# The in-round model: P(A) may only rise with the base, the knockdown lead and its recency.
RISING = (0, 1, 2)
IN_ROUND_PARAMS = {"max_iter": 200, "max_depth": 3, "min_samples_leaf": 200}
FIT_FROM = date(2019, 1, 1)  # the first day of the moments the in-round model is fitted on


def moments(
    fights: pl.DataFrame, actions: pl.DataFrame, round_times: pl.DataFrame, step_s: int = 30
) -> pl.DataFrame:
    """One row per fight, round and grid second (30, 60, ..., 270) at which the fight was going.

    An action's time in the round is `elapsed_s`, or its timestamp less the round's start when
    `elapsed_s` is missing; an action before the start or after the round's length is dropped.
    The length is the logged one, or the record's (the finish second in the last round of a
    finish, 300 s otherwise) where the round's end was not logged. `end_time_s` counts from the
    start of `end_round`: a fight is going at a moment of an earlier round, or of `end_round`
    before `end_time_s`, and a decision at every moment.
    Only fights with a winner and a modern format, and only rounds with logged times.

    Per fighter: knockdowns, takedowns, submission attempts and reversals so far in the round
    (an action at the moment's second counts), and seconds since the fighter's last knockdown in
    the round (300 when none). `after_kd` marks the first moment after a knockdown, and
    `finish_next_60` is 1 or 2 when A or B finishes the fight in the next 60 s of this round.
    """
    kept = fights.filter(pl.col("outcome").is_in(["a", "b"]) & pl.col("modern_format")).select(
        "fight_id", "event_date", "outcome", "method_class", "end_round", "end_time_s",
        "scheduled_rounds",
    )  # fmt: skip
    grid = pl.DataFrame(
        {"elapsed_s": range(step_s, ROUND_S, step_s)}, schema={"elapsed_s": pl.Int32}
    )
    going = (
        round_times.select("fight_id", "round")
        .join(kept, on="fight_id")
        .filter(pl.col("round") <= pl.col("end_round"))
        .join(grid, how="cross")
        .filter(
            (pl.col("round") < pl.col("end_round"))
            | (pl.col("method_class") == "decision")
            | (pl.col("elapsed_s") < pl.col("end_time_s"))
        )
    )
    finished_here = (pl.col("round") == pl.col("end_round")) & (
        pl.col("method_class") != "decision"
    )
    timed = (
        actions.filter(pl.col("type").is_in(list(COUNTED)) & pl.col("side").is_in(["a", "b"]))
        .join(round_times, on=["fight_id", "round"])
        .join(kept.select("fight_id", "end_round", "end_time_s", "method_class"), on="fight_id")
        .with_columns(
            t=pl.coalesce(
                pl.col("elapsed_s").cast(pl.Float64),
                (pl.col("ts") - pl.col("start_ts")).dt.total_microseconds() / 1e6,
            ),
            length=pl.coalesce(
                (pl.col("end_ts") - pl.col("start_ts")).dt.total_microseconds() / 1e6,
                pl.when(finished_here).then(pl.col("end_time_s")).otherwise(ROUND_S),
            ),
        )
        .filter((pl.col("t") >= 0) & (pl.col("t") <= pl.col("length")))
        .select("fight_id", "round", "type", "side", "t")
    )
    key = ["fight_id", "round", "elapsed_s"]
    knockdown = pl.col("type") == "knockdown"
    first_moment = ((pl.col("t") / step_s).ceil() * step_s).clip(lower_bound=step_s)
    counts = (
        going.select(key)
        .join(timed, on=["fight_id", "round"])
        .filter(pl.col("t") <= pl.col("elapsed_s"))
        .group_by(key)
        .agg(
            *[
                ((pl.col("type") == kind) & (pl.col("side") == side)).sum().alias(f"{short}_{side}")
                for kind, short in COUNTED.items()
                for side in ("a", "b")
            ],
            *[
                (pl.col("elapsed_s") - pl.col("t"))
                .filter(knockdown & (pl.col("side") == side))
                .min()
                .alias(f"since_kd_{side}")
                for side in ("a", "b")
            ],
            # A knockdown marks the first grid moment at or after it (the first, if at 0 s).
            after_kd=(knockdown & (first_moment == pl.col("elapsed_s"))).any(),
        )
    )
    tallies = [f"{short}_{side}" for short in ("kd", "td", "sub", "rev") for side in ("a", "b")]
    soon = (
        (pl.col("method_class") != "decision")
        & (pl.col("round") == pl.col("end_round"))
        & (pl.col("end_time_s") - pl.col("elapsed_s") <= FINISH_S)
    )
    return (
        going.join(counts, on=key, how="left")
        .with_columns(
            *[pl.col(name).fill_null(0).cast(pl.Int32) for name in tallies],
            *[
                pl.col(f"since_kd_{side}").fill_null(NO_KNOCKDOWN).cast(pl.Float64)
                for side in ("a", "b")
            ],
            after_kd=pl.col("after_kd").fill_null(False),
            a_won=pl.col("outcome") == "a",
            finish_next_60=pl.when(soon)
            .then(pl.when(pl.col("outcome") == "a").then(1).otherwise(2))
            .otherwise(0)
            .cast(pl.Int8),
        )
        .select(
            "fight_id",
            "event_date",
            "round",
            "elapsed_s",
            "scheduled_rounds",
            "a_won",
            "kd_a",
            "kd_b",
            "since_kd_a",
            "since_kd_b",
            "td_a",
            "td_b",
            "sub_a",
            "sub_b",
            "rev_a",
            "rev_b",
            "after_kd",
            "finish_next_60",
        )  # fmt: skip
        .sort("event_date", "fight_id", "round", "elapsed_s")
    )


def _log_odds(p: pl.Expr) -> pl.Expr:
    q = p.clip(1e-4, 1 - 1e-4)
    return (q / (1 - q)).log()


def with_base(moments: pl.DataFrame, scored: pl.DataFrame, fights: pl.DataFrame) -> pl.DataFrame:
    """Each moment with `z_before`: the round-break model's log-odds (`p_stack`) at the break
    before this round, or the pre-fight price's (`prior`) in round 1. Moments with neither are
    dropped."""
    breaks = scored.select(
        "fight_id",
        (pl.col("after_round") + 1).cast(moments.schema["round"]).alias("round"),
        _log_odds(pl.col("p_stack")).alias("z_break"),
    )
    priors = fights.select("fight_id", _log_odds(pl.col("prior")).alias("z_prior"))
    return (
        moments.with_row_index("order")
        .join(breaks, on=["fight_id", "round"], how="left")
        .join(priors, on="fight_id", how="left")
        .with_columns(
            z_before=pl.when(pl.col("round") == 1)
            .then(pl.col("z_prior"))
            .otherwise(pl.col("z_break"))
        )
        .filter(pl.col("z_before").is_not_null())
        .sort("order")
        .drop("order", "z_break", "z_prior")
    )


def features(rows: pl.DataFrame) -> tuple[Array, Array]:
    """Mirror-changing columns (the base; the knockdown lead and how much more recent A's last
    knockdown is; the takedown, submission-attempt and reversal leads), then mirror-blind ones
    (round, share of the round gone, scheduled rounds, knockdowns by both)."""

    def column(name: str) -> Array:
        values: Array = rows[name].cast(pl.Float64).to_numpy()
        return values

    anti = np.column_stack(
        [
            column("z_before"),
            column("kd_a") - column("kd_b"),
            column("since_kd_b") - column("since_kd_a"),
            column("td_a") - column("td_b"),
            column("sub_a") - column("sub_b"),
            column("rev_a") - column("rev_b"),
        ]
    )
    sym = np.column_stack(
        [
            column("round"),
            column("elapsed_s") / ROUND_S,
            column("scheduled_rounds"),
            column("kd_a") + column("kd_b"),
        ]
    )
    return anti, sym


@dataclass
class InRound:
    """P(A wins) at a moment inside a round, from the last break's reading and the round so far."""

    model: AntisymmetricBinary

    @classmethod
    def fit(cls, rows: pl.DataFrame) -> InRound:
        labels = rows["a_won"].cast(pl.Float64).to_numpy()
        return cls(AntisymmetricBinary(RISING, **IN_ROUND_PARAMS).fit(*features(rows), labels))

    def predict(self, rows: pl.DataFrame) -> Array:
        return self.model.predict(*features(rows))


def fitted(
    fights: pl.DataFrame,
    rounds: pl.DataFrame,
    judges: pl.DataFrame,
    grid: pl.DataFrame,
    fit_from: date,
    before: date,
) -> tuple[InRound, pl.DataFrame]:
    """The in-round model fitted on the moments of `grid` from `fit_from` to `before`, each with
    the round-break reading of a yearly refit on earlier fights; and those moments."""
    day = pl.col("event_date")
    stack_start = fit_from.replace(year=fit_from.year - 1)
    earlier = fights.filter(day < before)
    _, bases, _ = walk_forward(earlier, rounds, judges, stack_start, fit_from, refit_months=12)
    rows = with_base(grid.filter(day.is_between(fit_from, before, closed="left")), bases, fights)
    return InRound.fit(rows), rows
