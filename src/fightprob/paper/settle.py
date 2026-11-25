"""Settle a paper-trading run on how Kalshi settled each contract, and summarise it."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.paper.live import CHECKPOINTS, ORDERS, read_lines

Json = dict[str, Any]

ORDER_SCHEMA = {
    "fight_id": pl.String, "rule": pl.String, "ticker": pl.String, "side": pl.String,
    "fighter": pl.String, "k": pl.Int32, "after_round": pl.Int32, "model": pl.Float64,
    "limit": pl.Float64, "best_ask": pl.Float64, "best_size": pl.Float64,
    "contracts": pl.Float64, "paid": pl.Float64, "fee": pl.Float64, "budget_left": pl.Float64,
}  # fmt: skip


def load_run(folder: Path) -> tuple[pl.DataFrame, list[Json]]:
    """A run's orders (every contract looked at, bought or not) and its checkpoints."""
    orders = [{key: row.get(key) for key in ORDER_SCHEMA} for row in read_lines(folder / ORDERS)]
    return pl.DataFrame(orders, schema=ORDER_SCHEMA), read_lines(folder / CHECKPOINTS)


def settle(orders: pl.DataFrame, results: pl.DataFrame) -> pl.DataFrame:
    """Orders with `result` (Kalshi's "yes" or "no", null while unsettled), `payoff` and
    `pnl`. A bought side pays a dollar a contract when it matches the result."""
    settled = orders.join(results.select("ticker", "result"), on="ticker", how="left")
    pays = pl.col("side") == pl.col("result")
    return settled.with_columns(
        payoff=pl.when(pl.col("result").is_null())
        .then(None)
        .otherwise(pl.when(pays).then(pl.col("contracts")).otherwise(0.0))
    ).with_columns(pnl=pl.col("payoff") - pl.col("paid") - pl.col("fee"))


def summary(settled: pl.DataFrame) -> pl.DataFrame:
    """Per rule and in all: contracts looked at, buys, dollars paid and fees, profit on the
    settled ones, and the return on what was paid. The winner rule's sell, a no bought against
    the yes held, is neither a buy nor money paid, since Kalshi nets the two; its fee counts."""
    bought = pl.col("contracts") > 0
    sold = (pl.col("rule") == "winner") & (pl.col("side") == "no")
    aggregates = [
        pl.len().alias("looked_at"),
        (bought & ~sold).sum().alias("buys"),
        pl.col("paid").filter(bought & ~sold).sum().alias("paid"),
        pl.col("fee").filter(bought).sum().alias("fees"),
        pl.col("pnl").filter(bought).sum().alias("profit"),
        (bought & pl.col("result").is_null()).sum().alias("unsettled"),
    ]
    by_rule = settled.group_by("rule").agg(aggregates).sort("rule")
    total = settled.select(aggregates).with_columns(rule=pl.lit("all"))
    table = pl.concat([by_rule, total.select(by_rule.columns)])
    return table.with_columns(**{"return": pl.col("profit") / (pl.col("paid") + pl.col("fees"))})


def timing(checkpoints: list[Json]) -> pl.DataFrame:
    """Each round break's status and how long after the bell it was acted on."""
    rows = [
        {
            "fight": f"{row['fighter_a']} vs {row['fighter_b']}",
            "after_round": row["after_round"],
            "status": row["status"],
            "seconds_after_bell": (
                datetime.fromisoformat(row["acted_ts"]) - datetime.fromisoformat(row["bell_ts"])
            ).total_seconds(),
        }
        for row in checkpoints
    ]
    schema = {"fight": pl.String, "after_round": pl.Int32, "status": pl.String,
              "seconds_after_bell": pl.Float64}  # fmt: skip
    return pl.DataFrame(rows, schema=schema)
