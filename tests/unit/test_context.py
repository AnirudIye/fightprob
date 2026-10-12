from datetime import date
from pathlib import Path

import polars as pl
import pytest

from fightprob.data.context import (
    load_method_odds,
    method_features,
)
from fightprob.data.names import pair_key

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
