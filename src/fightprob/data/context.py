"""Pre-fight context beyond the winner price.

Three groups of features, each known before the first bell:

- method: how the sportsbook expected the fight to end. The odds file prices each fighter
  to win by decision, by knockout and by submission. From those come the chance the
  fight goes the distance, and how each fighter's chances shift if it does or does not;
- body: the fighters' ages and reach, from UFC's live feed;
- division: the weight limit and whether it is a women's bout.

Columns named `anti_*` change sign when fighters A and B are swapped and columns named
`sym_*` do not, which is what the symmetric models need to know about them.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fightprob.data.names import normalise_name, pair_key
from fightprob.data.odds import american_to_probability

GROUPS = ("method", "body", "division")
_METHODS = ("dec", "ko", "sub")
_DAYS_PER_YEAR = 365.25

# Upper weight limit of each division, in pounds. Heavyweight fighters weigh in anywhere
# from 206 to 265; the limit is used like the others.
_LIMITS = {
    "strawweight": 115.0,
    "flyweight": 125.0,
    "bantamweight": 135.0,
    "featherweight": 145.0,
    "lightweight": 155.0,
    "welterweight": 170.0,
    "middleweight": 185.0,
    "light heavyweight": 205.0,
    "heavyweight": 265.0,
}


def load_method_odds(raw_dir: Path) -> pl.DataFrame:
    """Vig-free probabilities of the six ways a fight can be won, per corner.

    Only fights with all six prices are kept. The six implied probabilities are scaled to
    sum to one, which drops the bookmaker's margin and the small chance of a draw.
    """
    corners = [f"{corner}_{method}" for corner in ("r", "b") for method in _METHODS]
    raw = pl.read_csv(raw_dir / "ufc-master.csv", infer_schema=False).select(
        event_date=pl.col("date").str.to_date("%Y-%m-%d"),
        fighter_red=pl.col("R_fighter").str.strip_chars(),
        fighter_blue=pl.col("B_fighter").str.strip_chars(),
        # American odds are never between -100 and +100; such a value is a data error.
        **{
            name: pl.when(pl.col(f"{name}_odds").cast(pl.Float64).abs() >= 100).then(
                american_to_probability(f"{name}_odds")
            )
            for name in corners
        },
    )
    priced = raw.drop_nulls(corners).with_columns(total=pl.sum_horizontal(corners))
    keys = [
        pair_key(red, blue)
        for red, blue in zip(priced["fighter_red"], priced["fighter_blue"], strict=True)
    ]
    red_keys = [normalise_name(name) for name in priced["fighter_red"]]
    return priced.select(
        "event_date",
        pair_key=pl.Series(keys, dtype=pl.String),
        red_key=pl.Series(red_keys, dtype=pl.String),
        method_overround=pl.col("total") - 1,
        **{f"p_{name}": pl.col(name) / pl.col("total") for name in corners},
    ).unique(subset=["event_date", "pair_key"], keep="first")


def _logit(p: pl.Expr) -> pl.Expr:
    clipped = p.clip(0.005, 0.995)
    return (clipped / (1 - clipped)).log()


def method_features(fights: pl.DataFrame, method_odds: pl.DataFrame) -> pl.DataFrame:
    """Per fight: the market's view of how it ends, oriented to fighter A.

    `anti_decision_tilt` is how much better A's chances are in a decision than overall,
    in log-odds, and `anti_finish_tilt` the same inside the distance. Both are measured
    against the winner probability implied by the same six prices, so a fight whose
    method prices say nothing beyond the winner price has tilts of zero.
    """
    a_names = [normalise_name(name) for name in fights["fighter_a"]]
    joined = fights.select(
        "fight_id", "event_date", "pair_key", a_key=pl.Series(a_names, dtype=pl.String)
    ).join(method_odds, on=["event_date", "pair_key"], how="inner")
    a_is_red = pl.col("a_key") == pl.col("red_key")

    def of(side: str, method: str) -> pl.Expr:
        red, blue = pl.col(f"p_r_{method}"), pl.col(f"p_b_{method}")
        return pl.when(a_is_red == (side == "a")).then(red).otherwise(blue)

    decision_a, decision_b = of("a", "dec"), of("b", "dec")
    finish_a = of("a", "ko") + of("a", "sub")
    finish_b = of("b", "ko") + of("b", "sub")
    overall = _logit(decision_a + finish_a)
    return joined.select(
        "fight_id",
        anti_decision_tilt=_logit(decision_a / (decision_a + decision_b)) - overall,
        anti_finish_tilt=_logit(finish_a / (finish_a + finish_b)) - overall,
        sym_distance=decision_a + decision_b,
        sym_knockout=of("a", "ko") + of("b", "ko"),
    )


def body_features(fights: pl.DataFrame, live_fights: pl.DataFrame) -> pl.DataFrame:
    """Per fight: age and reach gaps (A minus B) and the older fighter's age."""

    def of(side: str, name: str) -> pl.Expr:
        red, blue = pl.col(f"red_{name}"), pl.col(f"blue_{name}")
        return pl.when(pl.col("a_is_red") == (side == "a")).then(red).otherwise(blue)

    def age(side: str) -> pl.Expr:
        born = of(side, "dob").str.to_date("%Y-%m-%d", strict=False)
        return (pl.col("event_date") - born).dt.total_days() / _DAYS_PER_YEAR

    joined = fights.select("fight_id", "event_date").join(
        live_fights.select(
            "fight_id", "a_is_red", "red_dob", "blue_dob", "red_reach", "blue_reach"
        ),
        on="fight_id",
        how="inner",
    )
    return joined.select(
        "fight_id",
        anti_age=age("a") - age("b"),
        anti_reach=of("a", "reach") - of("b", "reach"),
        sym_older_age=pl.max_horizontal(age("a"), age("b")),
    )


def division_features(fights: pl.DataFrame) -> pl.DataFrame:
    """Per fight: the division's weight limit in pounds and whether it is a women's bout."""
    name = pl.col("weight_class").str.to_lowercase()
    limit = pl.lit(None, dtype=pl.Float64)
    # "Light heavyweight" contains "heavyweight", so the longer names are tried last
    # and win: each later match overwrites the earlier one.
    for division in sorted(_LIMITS, key=len):
        limit = pl.when(name.str.contains(division)).then(_LIMITS[division]).otherwise(limit)
    return fights.select(
        "fight_id",
        sym_weight_limit=limit,
        sym_womens=name.str.contains("women").cast(pl.Float64),
    )


def attach_context(
    fights: pl.DataFrame,
    *,
    method_odds: pl.DataFrame | None = None,
    live_fights: pl.DataFrame | None = None,
    groups: tuple[str, ...] = GROUPS,
) -> pl.DataFrame:
    """Add the chosen groups' `anti_*` and `sym_*` columns to the fights.

    A fight without a group's source data gets nulls for it. The boosted models accept
    nulls; the linear model reads a missing antisymmetric value as zero, meaning "no
    information either way".
    """
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown context groups: {sorted(unknown)}")
    result = fights
    if "method" in groups:
        if method_odds is None:
            raise ValueError("the method group needs the method odds")
        result = result.join(method_features(fights, method_odds), on="fight_id", how="left")
    if "body" in groups:
        if live_fights is None:
            raise ValueError("the body group needs the live feed's fight table")
        result = result.join(body_features(fights, live_fights), on="fight_id", how="left")
    if "division" in groups:
        result = result.join(division_features(fights), on="fight_id", how="left")
    return result
