"""A small synthetic league for model tests: skill drives strikes, strikes drive results."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl

from fightprob.models.round_score import ROUND_STATS

Json = dict[str, Any]


def make_league(
    fights: int = 500, seed: int = 0
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return (fights, rounds, judge_rounds) in the shape of the processed tables."""
    rng = np.random.default_rng(seed)
    fight_rows: list[Json] = []
    round_rows: list[Json] = []
    judge_rows: list[Json] = []
    start = date(2015, 1, 1)
    for index in range(fights):
        fight_id = f"f{index:04d}"
        skill = rng.normal(0, 1.0)  # fighter A's edge
        prior = float(1 / (1 + np.exp(-skill + rng.normal(0, 0.5))))
        scheduled = 5 if index % 10 == 0 else 3
        cards = np.zeros(3)
        outcome, method, end_round, end_time = None, "decision", scheduled, 300
        for number in range(1, scheduled + 1):
            sig_a = int(rng.poisson(18 * np.exp(0.25 * skill)))
            sig_b = int(rng.poisson(18 * np.exp(-0.25 * skill)))
            finish = rng.uniform() < 0.12
            for side, sig in (("a", sig_a), ("b", sig_b)):
                row: Json = {name: 0 for name in ROUND_STATS}
                row.update(fight_id=fight_id, round=number, side=side, fighter=f"{fight_id}{side}")
                row.update(
                    sig_landed=sig, sig_att=sig * 2, total_landed=sig + 3, total_att=sig * 2 + 4
                )
                row.update(
                    head_landed=sig // 2, distance_landed=sig, ctrl_s=10 if side == "a" else 5
                )
                round_rows.append(row)
            if finish:
                a_finishes = rng.uniform() < 1 / (1 + np.exp(-(skill + (sig_a - sig_b) / 8)))
                outcome, method, end_round, end_time = (
                    ("a" if a_finishes else "b"),
                    "ko_tko",
                    number,
                    150,
                )
                break
            for judge in range(3):
                for_a = rng.uniform() < 1 / (1 + np.exp(-(sig_a - sig_b) / 4))
                cards[judge] += 1 if for_a else -1
                judge_rows.append(
                    {"fight_id": fight_id, "judge_id": judge, "judge_name": f"judge {judge}",
                     "round": number, "score_a": 10 if for_a else 9, "score_b": 9 if for_a else 10}
                )  # fmt: skip
        if outcome is None:
            outcome = "a" if (cards > 0).sum() >= 2 else "b"
        fight_rows.append(
            {"fight_id": fight_id, "event": "Synthetic",
             "event_date": start + timedelta(days=7 * index),
             "fighter_a": f"{fight_id}a", "fighter_b": f"{fight_id}b", "outcome": outcome,
             "method_class": method, "end_round": end_round, "end_time_s": end_time,
             "scheduled_rounds": scheduled, "modern_format": True, "prior": prior}
        )  # fmt: skip
    ints = {name: pl.Int32 for name in ROUND_STATS}
    return (
        pl.DataFrame(
            fight_rows, schema_overrides={"end_round": pl.Int32, "scheduled_rounds": pl.Int32}
        ),
        pl.DataFrame(round_rows, schema_overrides={"round": pl.Int32, **ints}),
        pl.DataFrame(judge_rows, schema_overrides={"round": pl.Int32}),
    )


def mirror_league(
    fights: pl.DataFrame, rounds: pl.DataFrame, judge_rounds: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """The same league with fighters A and B swapped in every fight."""
    swap = pl.when(pl.col("outcome") == "a").then(pl.lit("b")).otherwise(pl.lit("a"))
    return (
        fights.with_columns(
            outcome=swap, prior=1 - pl.col("prior"),
            fighter_a=pl.col("fighter_b"), fighter_b=pl.col("fighter_a"),
        ),
        rounds.with_columns(
            side=pl.when(pl.col("side") == "a").then(pl.lit("b")).otherwise(pl.lit("a"))
        ),
        judge_rounds.with_columns(score_a=pl.col("score_b"), score_b=pl.col("score_a")),
    )  # fmt: skip
