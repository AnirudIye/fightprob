"""Pre-fight context beyond the winner price: how the market expects the fight to end.

The odds file prices each fighter to win by decision, by knockout and by submission.
From those come the chance the fight goes the distance, and how each fighter's chances
shift if it does or does not.

Columns named `anti_*` change sign when fighters A and B are swapped and columns named
`sym_*` do not, which is what the symmetric models need to know about them.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fightprob.data.names import normalise_name, pair_key
from fightprob.data.odds import american_to_probability

_METHODS = ("dec", "ko", "sub")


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
