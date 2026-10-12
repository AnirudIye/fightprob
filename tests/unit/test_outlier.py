from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
import pytest

from fightprob.eval import outlier
from fightprob.eval.outlier import GAP, KALSHI, MODEL, POLYMARKET, Settings
from fightprob.markets.polymarket_tape import TRADE_SCHEMA as POLYMARKET_SCHEMA
from fightprob.markets.tape import TRADE_SCHEMA as KALSHI_SCHEMA

Json = dict[str, Any]
BELL = datetime(2026, 10, 11, 2, 0, tzinfo=UTC)
TS = pl.Datetime("us", "UTC")


def _at(seconds: float) -> datetime:
    return BELL + timedelta(seconds=seconds)


def _prints(rows: list[tuple[str, float, int]]) -> pl.DataFrame:
    """(fight, seconds from the bell, price of fighter A in 1e-4 dollars)."""
    return pl.DataFrame(
        [{"fight_id": f, "ts": _at(s), "price_a_e4": p, "size_e2": 100} for f, s, p in rows],
        schema={"fight_id": pl.String, "ts": TS, "price_a_e4": pl.Int64, "size_e2": pl.Int64},
    )


def _timed(rows: list[tuple[str, float, bool]], next_start_s: float | None = 70) -> pl.DataFrame:
    """(fight, model probability of A, whether A won)."""
    return pl.DataFrame(
        [
            {"fight_id": f, "after_round": 1, "p_stack": p, "a_won": won, "bell_ts": BELL,
             "next_start_ts": None if next_start_s is None else _at(next_start_s)}
            for f, p, won in rows
        ],
        schema_overrides={"after_round": pl.Int32, "bell_ts": TS, "next_start_ts": TS},
    )  # fmt: skip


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


def test_scan_drops_stale_prices_and_looks_after_the_next_round_starts() -> None:
    prints = {
        KALSHI: _prints([("f1", 5, 6000), ("f1", 25, 6200), ("f2", 5, 5000)]),
        POLYMARKET: _prints([("f1", 8, 5000), ("f2", -200, 5000)]),
    }
    settings = Settings(scan_offsets_s=(10, 30, 80))
    looks = outlier.scan(_timed([("f1", 0.6, True), ("f2", 0.5, True)]), prints, settings)
    # f2's Polymarket print is over a minute old; the +80 s look is inside round 2.
    assert looks.select("fight_id", "look_s").rows() == [("f1", 10), ("f1", 30)]
    first = looks.row(0, named=True)
    assert first["p_kalshi"] == pytest.approx(0.60) and first["p_polymarket"] == pytest.approx(0.50)
    assert first["age_polymarket"] == pytest.approx(2.0)
    # A print after the look is never read: at +10 s Kalshi is still 0.60.
    assert looks.row(1, named=True)["p_kalshi"] == pytest.approx(0.62)


def _looks(rows: list[tuple[str, int, float, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"fight_id": f, "after_round": 1, "look_s": s, "ts": _at(s), "next_start_ts": None,
             "p_model": m, "p_kalshi": k, "p_polymarket": p}
            for f, s, m, k, p in rows
        ],
        schema_overrides={"ts": TS, "next_start_ts": TS},
    )  # fmt: skip


def test_the_rule_fires_when_the_model_sits_with_one_venue_and_far_from_the_other() -> None:
    looks = _looks(
        [
            ("cheap_on_poly", 10, 0.62, 0.60, 0.48),  # Polymarket underprices A
            ("dear_on_kalshi", 10, 0.30, 0.45, 0.32),  # Kalshi overprices A
            ("model_alone", 10, 0.80, 0.60, 0.61),  # far from both: no trade
            ("all_agree", 10, 0.60, 0.61, 0.59),
            ("later", 10, 0.60, 0.61, 0.59),
            ("later", 20, 0.60, 0.61, 0.45),
            ("later", 30, 0.60, 0.61, 0.30),
        ]
    )
    found = {row["fight_id"]: row for row in outlier.signals(looks, Settings()).rows(named=True)}
    assert sorted(found) == ["cheap_on_poly", "dear_on_kalshi", "later"]
    cheap = found["cheap_on_poly"]
    assert (cheap["far_venue"], cheap["near_venue"], cheap["side"]) == (POLYMARKET, KALSHI, "a")
    # Buy A on Polymarket at 0.48; the hedge is B on Kalshi at 1 - 0.60.
    assert cheap["seen_far"] == pytest.approx(0.48) and cheap["seen_near"] == pytest.approx(0.40)
    dear = found["dear_on_kalshi"]
    assert (dear["far_venue"], dear["side"]) == (KALSHI, "b")
    assert dear["seen_far"] == pytest.approx(0.55) and dear["seen_near"] == pytest.approx(0.32)
    assert found["later"]["look_s"] == 20  # the first look at which it fires, once


def test_comparison_rules_ignore_the_model_or_the_second_venue() -> None:
    looks = _looks([("f1", 10, 0.90, 0.60, 0.45), ("f2", 10, 0.50, 0.61, 0.60)])
    gap = outlier.signals(looks, Settings(rule=GAP)).rows(named=True)
    assert [(row["fight_id"], row["far_venue"], row["side"]) for row in gap] == [
        ("f1", POLYMARKET, "a")  # A is cheaper on Polymarket; the model's 0.90 plays no part
    ]
    model = {
        r["fight_id"]: r for r in outlier.signals(looks, Settings(rule=MODEL)).rows(named=True)
    }
    assert (model["f1"]["far_venue"], model["f1"]["side"]) == (KALSHI, "a")
    assert (model["f2"]["far_venue"], model["f2"]["side"]) == (KALSHI, "b")


def test_looser_thresholds_never_remove_a_signal() -> None:
    looks = _looks([(f"f{i}", 10, 0.5, 0.5 + i / 100, 0.5 - i / 50) for i in range(12)])
    strict = outlier.signals(looks, Settings(close=0.03, far=0.10))
    loose = outlier.signals(looks, replace(Settings(), close=0.05, far=0.08))
    assert set(strict["fight_id"]) <= set(loose["fight_id"]) and loose.height > strict.height
