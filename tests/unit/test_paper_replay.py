from datetime import UTC, datetime

import polars as pl
import pytest

from fightprob.paper import settle

BELL = datetime(2026, 10, 11, 2, 0, tzinfo=UTC)


def test_settling_pays_the_side_that_matches_the_result() -> None:
    orders = pl.DataFrame(
        {
            "rule": ["decision", "lasts", "distance"],
            "ticker": ["D", "L", "X"],
            "side": ["yes", "no", "yes"],
            "contracts": [100.0, 50.0, 0.0],
            "paid": [40.0, 30.0, 0.0],
            "fee": [1.0, 1.0, 0.0],
        },
    )
    results = pl.DataFrame({"ticker": ["D", "L", "X"], "result": ["yes", "yes", "no"]})
    settled = settle.settle(orders, results)
    assert settled["pnl"].to_list() == pytest.approx([59.0, -31.0, 0.0])
    table = {row["rule"]: row for row in settle.summary(settled).iter_rows(named=True)}
    assert table["all"]["buys"] == 2 and table["all"]["profit"] == pytest.approx(28.0)
    assert table["all"]["return"] == pytest.approx(28.0 / 72.0)
