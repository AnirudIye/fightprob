from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fightprob.eval.inround import against_market

START = datetime(2025, 6, 1, 3, 0, tzinfo=UTC)


def test_each_moment_gets_the_price_of_the_fifteen_seconds_before_it_and_no_later() -> None:
    rows = pl.DataFrame(
        {"fight_id": ["f1"] * 3, "round": [1, 1, 1], "elapsed_s": [30, 60, 90],
         "z_before": [0.0, 0.0, 0.0], "a_won": [True] * 3},
        schema_overrides={"round": pl.Int32, "elapsed_s": pl.Int32},
    )  # fmt: skip
    times = pl.DataFrame(
        {"fight_id": ["f1"], "round": [1], "start_ts": [START],
         "end_ts": [START + timedelta(minutes=5)]},
        schema_overrides={"round": pl.Int32},
    )  # fmt: skip

    def trade(second: float, price: float) -> dict[str, object]:
        return {"fight_id": "f1", "ts": START + timedelta(seconds=second),
                "price_a_e4": int(price * 10_000), "size_e2": 100}  # fmt: skip

    prints = pl.DataFrame(
        [
            trade(25, 0.60),  # 5 s before the first moment
            trade(40, 0.55),  # 20 s before the second, the only trade near it
            trade(85, 0.70),
            trade(90.000001, 0.90),  # a microsecond after the third moment
        ]
    )
    priced = against_market(rows, np.array([0.6, 0.7, 0.8]), times, prints)
    price = priced["p_kalshi"].to_list()
    assert price[0] == pytest.approx(0.60) and price[1] is None and price[2] == pytest.approx(0.70)
    assert priced["ts"].to_list() == [START + timedelta(seconds=s) for s in (30, 60, 90)]
    assert priced["p_model"].to_list() == [0.6, 0.7, 0.8]
    assert priced["p_hold"].to_list() == [0.5, 0.5, 0.5]
