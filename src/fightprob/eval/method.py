"""The model's chance of each way a fight can end, against Kalshi's method-of-victory market.

Kalshi's "Method of Victory" contracts (`KXUFCMOV`) pay a dollar on one of seven outcomes:
either fighter by decision, by KO/TKO/DQ or by submission, or a draw or no contest. Each
ticker ends in the fighter's code from the winner market (`KXUFCFIGHT-26OCT17ANHKOS-ANH`,
`KXUFCMOV-26OCT17ANHKOS-ANHDEC`), which says which outcome is fighter A's.

At a round break the model gives each fighter's chance of a decision win (the chance the fight
goes the distance, times the chance of winning on the cards) and of a finish (the chance of
winning, less that). It does not tell a knockout from a submission, so a fighter's finish
chance is shared between the two in the proportion the market prices them.

Trades are keyed by ticker rather than fight here (`by_ticker`), so that the distance
market's fills (`distance.capped_takes`) and prints work on each outcome as its own contract.
"""

from __future__ import annotations

import polars as pl

SERIES = "KXUFCMOV"
METHODS = {"DEC": "decision", "KOTKODQ": "ko", "SUB": "submission"}
FINISHES = ("ko", "submission")


def link_markets(markets: pl.DataFrame, kalshi_fights: pl.DataFrame) -> pl.DataFrame:
    """Each outcome's ticker with its fight, its fighter ("a", "b", or null for the draw)
    and its method, matched by event code and the winner market's fighter codes."""
    code = pl.col("event_ticker").str.replace(r"^[A-Z]+-", "")
    fights = kalshi_fights.select(
        "fight_id",
        code=code,
        code_a=pl.col("ticker_a").str.extract(r"-([A-Z0-9]+)$"),
        code_b=pl.col("ticker_b").str.extract(r"-([A-Z0-9]+)$"),
    ).filter(pl.col("code_a") != pl.col("code_b"))
    suffix = pl.col("ticker").str.extract(r"-([A-Z0-9]+)$")
    pattern = r"^(.*?)(" + "|".join(METHODS) + r")$"
    legs = markets.select(
        "ticker",
        code=code,
        who=suffix.str.extract(pattern, 1),
        how=suffix.str.extract(pattern, 2),
        draw=suffix == "DRAW",
    ).join(fights, on="code")
    fighter = (
        pl.when(pl.col("who") == pl.col("code_a"))
        .then(pl.lit("a"))
        .when(pl.col("who") == pl.col("code_b"))
        .then(pl.lit("b"))
    )
    method = (
        pl.when(pl.col("draw"))
        .then(pl.lit("draw"))
        .otherwise(pl.col("how").replace_strict(METHODS, default=None))
    )
    return legs.select("ticker", "fight_id", fighter=fighter, method=method).filter(
        (pl.col("method") == "draw")
        | (pl.col("method").is_not_null() & pl.col("fighter").is_not_null())
    )


def by_ticker(links: pl.DataFrame) -> pl.DataFrame:
    """Links that make each outcome its own "fight" for `distance.prints` and `asks`."""
    return links.select("ticker", fight_id="ticker")


def settlements(markets: pl.DataFrame) -> pl.DataFrame:
    """Each settled outcome as Kalshi paid it: `ticker`, `won`."""
    return markets.filter(pl.col("result").is_in(["yes", "no"])).select(
        "ticker", won=pl.col("result") == "yes"
    )


def leg_chances(scored: pl.DataFrame) -> pl.DataFrame:
    """Each fighter's chance of a decision and of a finish per checkpoint, from `p_sim`
    (fighter A wins), `p_distance` and `p_decision` (A wins on the cards)."""
    decision_a = pl.col("p_distance") * pl.col("p_decision")
    decision_b = pl.col("p_distance") * (1 - pl.col("p_decision"))
    return scored.with_columns(
        decision_a=decision_a,
        decision_b=decision_b,
        finish_a=(pl.col("p_sim") - decision_a).clip(0.0, 1.0),
        finish_b=(1 - pl.col("p_sim") - decision_b).clip(0.0, 1.0),
    )


def leg_model(legs: pl.DataFrame) -> pl.DataFrame:
    """`p_model` for each outcome at each checkpoint: the fighter's decision chance, or their
    finish chance times this method's share of the market's price for the fighter's two
    finishes (`p_share`, a price that may be older than the one traded). Null for the draw,
    and for a finish when either finish of that fighter has no price."""
    keys = ["fight_id", "after_round", "fighter"]
    both = (
        legs.filter(pl.col("method").is_in(FINISHES))
        .group_by(keys)
        .agg(both=pl.col("p_share").sum(), priced=pl.col("p_share").count())
        .filter((pl.col("priced") == len(FINISHES)) & (pl.col("both") > 0))
    )
    own = pl.when(pl.col("fighter") == "a")
    return (
        legs.join(both.drop("priced"), on=keys, how="left")
        .with_columns(
            p_model=pl.when(pl.col("method") == "decision")
            .then(own.then("decision_a").otherwise("decision_b"))
            .when(pl.col("method").is_in(FINISHES))
            .then(own.then("finish_a").otherwise("finish_b") * pl.col("p_share") / pl.col("both"))
        )
        .drop("both")
    )
