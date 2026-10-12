from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from synthetic import make_league, mirror_league

from fightprob.data.context import (
    attach_context,
    body_features,
    division_features,
    load_method_odds,
    method_features,
)
from fightprob.data.names import pair_key
from fightprob.models.logistic import design_matrix
from fightprob.models.winner import BASE_COLUMNS, fit_models, predict

FAST: dict[str, Any] = {"max_iter": 40}

# Red is the favourite and likelier to win inside the distance; blue's path is a decision.
ODDS = (
    "R_fighter,B_fighter,R_odds,B_odds,date,"
    "r_dec_odds,b_dec_odds,r_sub_odds,b_sub_odds,r_ko_odds,b_ko_odds"
    """
Rob Font,Jose Aldo,-150,130,2026-10-10,300,250,900,1500,150,1200
Brendan Allen,Chris Duncan,-200,170,2026-10-10,200,,400,900,500,300
Bad Row,Other Guy,-110,-110,2026-10-10,50,250,900,1500,150,1200
"""
)


def _fights() -> pl.DataFrame:
    rows = [
        {"fight_id": "f1", "fighter_a": "José Aldo", "fighter_b": "Rob Font"},
        {"fight_id": "f2", "fighter_a": "Brendan Allen", "fighter_b": "Chris Duncan"},
    ]
    return pl.DataFrame(rows).with_columns(
        event_date=pl.lit(date(2026, 10, 10)),
        pair_key=pl.Series([pair_key(r["fighter_a"], r["fighter_b"]) for r in rows]),
        weight_class=pl.Series(["UFC Bantamweight Title Bout", "Women's Flyweight Bout"]),
    )


@pytest.fixture
def odds_dir(tmp_path: Path) -> Path:
    (tmp_path / "ufc-master.csv").write_text(ODDS)
    return tmp_path


def test_method_odds_need_all_six_prices_and_sum_to_one(odds_dir: Path) -> None:
    odds = load_method_odds(odds_dir)
    # One fight lacks a price and one has odds of 50, which American odds cannot be.
    assert odds.height == 1
    row = odds.row(0, named=True)
    total = sum(row[f"p_{corner}_{method}"] for corner in "rb" for method in ("dec", "ko", "sub"))
    assert total == pytest.approx(1.0)
    assert row["method_overround"] > 0
    # +300 is 0.25 before the margin is removed.
    assert row["p_r_dec"] == pytest.approx(0.25 / (1 + row["method_overround"]))


def test_method_features_are_oriented_to_fighter_a_and_flip_with_the_fighters(
    odds_dir: Path,
) -> None:
    odds, fights = load_method_odds(odds_dir), _fights()
    features = method_features(fights, odds)
    assert features["fight_id"].to_list() == ["f1"]  # the other fight has no method prices
    row = features.row(0, named=True)
    # Aldo (blue, fighter A) is the underdog whose chances are best in a decision.
    assert row["anti_decision_tilt"] > 0 > row["anti_finish_tilt"]
    assert 0 < row["sym_knockout"] < 1 - row["sym_distance"]

    swapped = fights.with_columns(fighter_a=pl.col("fighter_b"), fighter_b=pl.col("fighter_a"))
    other = method_features(swapped, odds).row(0, named=True)
    for name in ("anti_decision_tilt", "anti_finish_tilt"):
        assert other[name] == pytest.approx(-row[name])
    for name in ("sym_distance", "sym_knockout"):
        assert other[name] == pytest.approx(row[name])


def test_body_features_use_the_corner_each_fighter_was_in() -> None:
    live = pl.DataFrame(
        [
            {"fight_id": "f1", "a_is_red": False, "red_dob": "1990-10-10",
             "blue_dob": "1986-10-10", "red_reach": 71.5, "blue_reach": 70.0},
            {"fight_id": "f2", "a_is_red": True, "red_dob": "not a date",
             "blue_dob": "1995-01-01", "red_reach": None, "blue_reach": 79.0},
        ]
    )  # fmt: skip
    features = body_features(_fights(), live).sort("fight_id")
    first = features.row(0, named=True)
    assert first["anti_age"] == pytest.approx(4.0, abs=0.01)  # A was in the blue corner
    assert first["anti_reach"] == pytest.approx(-1.5)
    assert first["sym_older_age"] == pytest.approx(40.0, abs=0.01)
    second = features.row(1, named=True)
    assert second["anti_age"] is None and second["anti_reach"] is None


def test_division_features_read_the_weight_limit_and_womens_bouts() -> None:
    names = [
        "Light Heavyweight Bout", "UFC Heavyweight Title Bout", "Women's Strawweight Bout",
        "Lightweight Bout", "Catch Weight Bout",
    ]  # fmt: skip
    fights = pl.DataFrame({"fight_id": [str(i) for i in range(5)], "weight_class": names})
    features = division_features(fights)
    assert features["sym_weight_limit"].to_list() == [205.0, 265.0, 115.0, 155.0, None]
    assert features["sym_womens"].to_list() == [0.0, 0.0, 1.0, 0.0, 0.0]


def test_attach_context_adds_only_the_chosen_groups(odds_dir: Path) -> None:
    fights = _fights()
    only = attach_context(fights, groups=("division",))
    assert [name for name in only.columns if name.startswith(("anti_", "sym_"))] == [
        "sym_weight_limit",
        "sym_womens",
    ]
    with_method = attach_context(fights, method_odds=load_method_odds(odds_dir), groups=("method",))
    assert with_method.height == fights.height  # a fight without prices keeps a null row
    assert with_method.filter(pl.col("fight_id") == "f2")["sym_distance"][0] is None
    with pytest.raises(ValueError, match="unknown context groups"):
        attach_context(fights, groups=("weather",))
    with pytest.raises(ValueError, match="needs the method odds"):
        attach_context(fights, groups=("method",))


def test_models_stay_mirror_symmetric_with_context_columns() -> None:
    fights, rounds, judge_rounds = make_league(300)
    # A made-up context: one antisymmetric column with gaps, one symmetric column.
    fights = fights.with_columns(
        anti_edge=pl.when(pl.int_range(pl.len()) % 7 == 0)
        .then(None)
        .otherwise((pl.col("prior") - 0.5) * 3),
        sym_pace=(pl.int_range(pl.len()) % 5).cast(pl.Float64),
    )
    cut = date(2019, 1, 1)
    models = fit_models(fights, rounds, judge_rounds, cut, None, **FAST)
    later = fights.filter(pl.col("event_date") >= cut)
    scored = predict(models, later, rounds)
    assert "anti_edge" in scored.columns
    # The linear model reads a missing antisymmetric value as zero.
    assert design_matrix(scored).shape[1] == 11

    mirrored_fights, mirrored_rounds, _ = mirror_league(later, rounds, judge_rounds)
    mirrored_fights = mirrored_fights.with_columns(anti_edge=-pl.col("anti_edge"))
    mirrored = predict(models, mirrored_fights, mirrored_rounds)
    joined = scored.join(mirrored, on=["fight_id", "after_round"], suffix="_m")
    for name in BASE_COLUMNS:
        assert (joined[name] + joined[f"{name}_m"]).to_numpy() == pytest.approx(1.0), name
