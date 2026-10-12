from datetime import UTC, datetime
from typing import Any

import polars as pl
import pytest

from fightprob.eval import outlier
from fightprob.eval.outlier import KALSHI, POLYMARKET, Settings
from fightprob.markets.polymarket_tape import TRADE_SCHEMA as POLYMARKET_SCHEMA
from fightprob.markets.tape import TRADE_SCHEMA as KALSHI_SCHEMA

Json = dict[str, Any]
BELL = datetime(2026, 10, 11, 2, 0, tzinfo=UTC)
TS = pl.Datetime("us", "UTC")


def test_kalshi_asks_read_a_no_purchase_as_buying_the_opponent() -> None:
    links = pl.DataFrame([{"fight_id": "f1", "ticker_a": "F1-A", "ticker_b": "F1-B"}])

    def trade(ticker: str, book_side: str, price_e4: int) -> Json:
        return {
            "trade_id": f"{ticker}{book_side}", "ticker": ticker, "created_ts": BELL,
            "yes_price_e4": price_e4, "count_e2": 500, "taker_book_side": book_side,
            "taker_outcome_side": "yes" if book_side == "bid" else "no", "is_block_trade": False,
        }  # fmt: skip

    trades = pl.DataFrame(
        [trade("F1-A", "bid", 6200), trade("F1-A", "ask", 6000), trade("F1-B", "bid", 4100)],
        schema=KALSHI_SCHEMA,
    )
    bought = outlier.kalshi_asks(links, trades).sort("price_e4")
    # YES in A's market buys A; NO there buys B at one dollar minus the price.
    assert bought.select("side", "price_e4").rows() == [("b", 4000), ("b", 4100), ("a", 6200)]


def test_polymarket_asks_read_a_sale_as_buying_the_other_outcome() -> None:
    links = pl.DataFrame([{"fight_id": "f1", "slug": "one", "first_is_a": False}])

    def trade(outcome: int, bought: bool, price_e4: int) -> Json:
        return {"slug": "one", "ts": BELL, "outcome_index": outcome, "taker_bought": bought,
                "price_e4": price_e4, "size_e2": 100}  # fmt: skip

    trades = pl.DataFrame(
        [trade(0, True, 3000), trade(0, False, 2800), trade(1, True, 7100)],
        schema=POLYMARKET_SCHEMA,
    )
    bought = outlier.polymarket_asks(links, trades).sort("price_e4")
    # The first outcome is fighter B here. Selling it at 0.28 buys A at 0.72.
    assert bought.select("side", "price_e4").rows() == [("b", 3000), ("a", 7100), ("a", 7200)]


def test_fees_follow_each_venue() -> None:
    settings = Settings()
    # Kalshi: 0.07 x 100 x 0.5 x 0.5 = $1.75. Polymarket: 0.05 x 100 x 0.2 x 0.8 = $0.80.
    assert outlier.taker_fee_e4(KALSHI, 5000, 10_000, settings) == 17_500
    assert outlier.taker_fee_e4(POLYMARKET, 2000, 10_000, settings) == 8_000
    # Kalshi rounds a fraction of a cent up; Polymarket does not round to the cent.
    assert outlier.taker_fee_e4(KALSHI, 5000, 100, settings) == 200
    assert outlier.taker_fee_e4(POLYMARKET, 5000, 100, settings) == 125


def test_settings_reject_values_that_make_no_sense() -> None:
    wrong: tuple[dict[str, Any], ...] = (
        {"close": 0.2, "far": 0.1},
        {"stake": 0.0},
        {"rule": "hunch"},
        {"slippage": -0.1},
    )
    for bad in wrong:
        with pytest.raises(ValueError):
            Settings(**bad)
