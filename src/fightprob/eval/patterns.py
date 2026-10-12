"""Where did betting the model against the market pay, and does it hold on other fights?

Every round break where the model and a venue's price differ by at least a set amount
becomes one paper bet on the model's side, filled and settled as in
`fightprob.eval.outlier`. Each bet is then described by a few traits that were known
when it was placed. The bets are split by date: traits that made money on the earlier
fights are the candidates, and the later fights are the test.

Slicing bets until something is profitable always finds something. The split is the
guard: a trait counts only for what it does on fights that played no part in choosing it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from fightprob.eval.market import KEYS
from fightprob.eval.outlier import MODEL, Settings, simulate

Json = dict[str, Any]

# What a bet's situation looked like when it was placed. Each trait sorts every bet into
# one of a few named groups; the list was fixed before any profit was looked at.
TRAITS: dict[str, pl.Expr] = {
    # How much of the fight is left.
    "rounds left": pl.when(pl.col("scheduled_rounds") - pl.col("after_round") == 1)
    .then(pl.lit("one"))
    .otherwise(pl.lit("two or more")),
    # What the bet paid per contract: a long shot, a favourite, or in between.
    "price paid": pl.when(pl.col("seen_far") < 0.30)
    .then(pl.lit("under 0.30"))
    .when(pl.col("seen_far") <= 0.70)
    .then(pl.lit("0.30 to 0.70"))
    .otherwise(pl.lit("over 0.70")),
    # How far the model was from the price.
    "gap": pl.when(pl.col("gap_size") < 0.10)
    .then(pl.lit("under 0.10"))
    .when(pl.col("gap_size") < 0.20)
    .then(pl.lit("0.10 to 0.20"))
    .otherwise(pl.lit("0.20 or more")),
    # Whether the model and the market named different winners, or only different odds.
    "pick": pl.when((pl.col("p_model") > 0.5) != (pl.col("p_venue") > 0.5))
    .then(pl.lit("different fighter"))
    .otherwise(pl.lit("same fighter")),
    # Whether the fighter backed was the favourite before the fight.
    "before the fight": pl.when((pl.col("side") == "a") == (pl.col("prior") > 0.5))
    .then(pl.lit("backs the favourite"))
    .otherwise(pl.lit("backs the underdog")),
    # Whether the model expected the judges to decide it.
    "distance": pl.when(pl.col("p_distance") >= 0.75)
    .then(pl.lit("decision likely"))
    .otherwise(pl.lit("finish live")),
    # Whether the fighter backed leads on the model's own estimate of the scorecards.
    "scorecard": pl.when((pl.col("side") == "a") == (pl.col("card_lead") > 0))
    .then(pl.lit("backs its leader"))
    .otherwise(pl.lit("backs the one behind")),
    "length": pl.when(pl.col("scheduled_rounds") == 5)
    .then(pl.lit("five rounds"))
    .otherwise(pl.lit("three rounds")),
}

# One idea stated before looking: with a round to go, the model's scorecard leader is not
# the fighter the market favours. A market that follows damage and momentum can lose
# track of rounds already banked, and the scorecard model reads those from the stat sheet.
BANKED_ROUNDS = (
    (pl.col("rounds left") == "one")
    & (pl.col("pick") == "different fighter")
    & (pl.col("scorecard") == "backs its leader")
)


def bets(
    timed: pl.DataFrame,
    prints: dict[str, pl.DataFrame],
    asks: dict[str, pl.DataFrame],
    settings: Settings,
    *,
    model: str = "p_stack",
) -> pl.DataFrame:
    """One filled paper bet per round break where the model is far enough from the venue.

    `settings.against` names the venue and `settings.far` the smallest gap that is bet.
    Each row carries the bet's cost, fee and profit and every trait in `TRAITS`.
    """
    if settings.rule != MODEL:
        raise ValueError("pattern bets use the model rule")
    trades = simulate(timed, prints, asks, settings, model=model)
    if trades.height == 0:
        return trades
    state = timed.select(
        *KEYS, "event_date", "scheduled_rounds", "prior", "p_distance", "card_lead"
    )
    described = (
        trades.filter(pl.col("far_contracts") > 0)
        .join(state, on=KEYS)
        .with_columns(
            p_venue=pl.col(f"p_{settings.against}"),
            # Rounded so that a gap of exactly ten points is not filed under ten.
            gap_size=(pl.col("p_model") - pl.col(f"p_{settings.against}")).abs().round(6),
            cost=pl.col("far_cost") + pl.col("far_fee"),
            pnl=pl.col("far_pnl"),
        )
    )
    return described.with_columns(**{name: trait for name, trait in TRAITS.items()}).with_columns(
        banked_rounds=BANKED_ROUNDS
    )


def result(placed: pl.DataFrame, *, draws: int = 2000, seed: int = 0) -> Json:
    """Bets, fights, money paid, profit and return, with a 95% interval on the return.

    The interval resamples fights and is None with fewer than ten of them.
    """
    if placed.height == 0:
        return {"bets": 0, "fights": 0, "cost": 0.0, "pnl": 0.0, "return": None,
                "low": None, "high": None}  # fmt: skip
    per_fight = placed.group_by("fight_id", maintain_order=True).agg(
        pl.col("pnl").sum(), pl.col("cost").sum()
    )
    pnl, cost = per_fight["pnl"].to_numpy(), per_fight["cost"].to_numpy()
    low = high = None
    if per_fight.height >= 10:
        picks = np.random.default_rng(seed).integers(0, len(pnl), size=(draws, len(pnl)))
        returns = pnl[picks].sum(axis=1) / cost[picks].sum(axis=1)
        low, high = (float(q) for q in np.quantile(returns, [0.025, 0.975]))
    return {
        "bets": placed.height,
        "fights": per_fight.height,
        "cost": float(cost.sum()),
        "pnl": float(pnl.sum()),
        "return": float(pnl.sum() / cost.sum()),
        "low": low,
        "high": high,
    }


def by_trait(placed: pl.DataFrame, traits: Sequence[str] = tuple(TRAITS)) -> pl.DataFrame:
    """The result of every group of every trait, one row each."""
    rows = [
        {"trait": trait, "group": group[0], **result(part)}
        for trait in traits
        for group, part in sorted(placed.partition_by(trait, as_dict=True).items())
    ]
    return pl.DataFrame(rows, infer_schema_length=None)


def split(placed: pl.DataFrame, cut: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Bets on fights before `cut`, and bets on fights from `cut` on."""
    return placed.filter(pl.col("event_date") < cut), placed.filter(pl.col("event_date") >= cut)


def winners(
    table: pl.DataFrame, *, min_bets: int = 25, clear: bool = True
) -> list[tuple[str, str]]:
    """The (trait, group) pairs that made money on enough bets to be worth testing.

    With `clear`, the whole 95% interval on the return has to be above zero. Without
    it any profit counts, which on a profitable stretch selects nearly every group and
    so tests nothing.
    """
    paid = (pl.col("low") > 0) if clear else (pl.col("pnl") > 0)
    chosen = table.filter((pl.col("bets") >= min_bets) & paid.fill_null(False))
    return list(zip(chosen["trait"].to_list(), chosen["group"].to_list(), strict=True))


def matching(
    placed: pl.DataFrame, chosen: Sequence[tuple[str, str]], *, every: bool = False
) -> pl.DataFrame:
    """Bets in at least one of the chosen groups, or with `every` in all of them."""
    if not chosen:
        return placed.clear()
    hits = [pl.col(trait) == group for trait, group in chosen]
    return placed.filter(pl.all_horizontal(hits) if every else pl.any_horizontal(hits))


def concentration(placed: pl.DataFrame, top: int = 10) -> Json:
    """How much of the profit a handful of bets made, and how many bets won at all."""
    best = placed.sort("pnl", descending=True).head(top)
    return {
        "top": best.height,
        "top_pnl": float(best["pnl"].sum()),
        "total_pnl": float(placed["pnl"].sum()),
        "share_won": float((placed["pnl"] > 0).mean()) if placed.height else None,  # type: ignore[arg-type]
        "cheapest_top_price": float(best["seen_far"].max()) if best.height else None,  # type: ignore[arg-type]
    }
