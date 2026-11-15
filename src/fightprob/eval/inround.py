"""The in-round model against Kalshi's price at the same moment."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.markets.inplay import WINDOW, price_from_prints


def against_market(
    rows: pl.DataFrame, p: NDArray[np.float64], round_times: pl.DataFrame, prints: pl.DataFrame
) -> pl.DataFrame:
    """Each moment with `p_model` (`p`), `p_hold` (the last break's reading, from `z_before`),
    its wall-clock time `ts` (the round's logged start plus `elapsed_s`) and `p_kalshi`, the
    volume-weighted price of fighter A over the 15 s ending at `ts`: null when nothing traded in
    them, and no trade after `ts` is read. Moments in a round with no logged start are dropped.
    """
    timed = (
        rows.with_columns(
            p_model=pl.Series(p, dtype=pl.Float64),
            p_hold=1 / (1 + (-pl.col("z_before")).exp()),
        )
        .join(round_times.select("fight_id", "round", "start_ts"), on=["fight_id", "round"])
        .filter(pl.col("start_ts").is_not_null())
        .with_columns(ts=pl.col("start_ts") + pl.duration(seconds=pl.col("elapsed_s")))
        .drop("start_ts")
    )
    # No falling back to an older trade: a moment with nothing in its window has no price.
    priced = price_from_prints(
        prints, timed.select("fight_id", "ts"), window=WINDOW, max_staleness=timedelta(0)
    )
    return timed.with_columns(p_kalshi=priced["p_market"])
