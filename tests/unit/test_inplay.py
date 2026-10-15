import math
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from fightprob.eval.market import (
    anchored,
    attach_market_prices,
    blend,
    fit_anchor,
    market_column,
)
from fightprob.eval.metrics import bootstrap_gap, correct, surprise
from fightprob.markets.inplay import price_at
from fightprob.markets.tape import TRADE_SCHEMA

Json = dict[str, Any]
BELL = datetime(2026, 10, 11, 2, 0, tzinfo=UTC)
LINKS = pl.DataFrame(
    [
        {"fight_id": "f1", "ticker_a": "F1-A", "ticker_b": "F1-B"},
        {"fight_id": "f2", "ticker_a": "F2-A", "ticker_b": "F2-B"},
    ]
)
TS = pl.Datetime("us", "UTC")


def _trade(ticker: str, seconds: float, price_e4: int, count_e2: int = 100) -> Json:
    when = BELL + timedelta(seconds=seconds)
    return {
        "trade_id": f"{ticker}-{seconds}-{price_e4}",
        "ticker": ticker,
        "created_ts": when,
        "yes_price_e4": price_e4,
        "count_e2": count_e2,
        "taker_book_side": "bid",
        "taker_outcome_side": "yes",
        "is_block_trade": False,
    }


def _moments(*rows: tuple[str, float]) -> pl.DataFrame:
    return pl.DataFrame(
        [{"fight_id": fight, "ts": BELL + timedelta(seconds=seconds)} for fight, seconds in rows],
        schema={"fight_id": pl.String, "ts": TS},
    )


TRADES = pl.DataFrame(
    [
        _trade("F1-A", -400, 2000),  # too old to be a fallback at the bell
        _trade("F1-A", -10, 6000, 300),
        _trade("F1-B", -5, 3000, 100),  # 0.70 on fighter A
        _trade("F1-A", 0, 8000, 100),  # exactly at the bell: included
        _trade("F1-B", 0, 2000, 100),  # same instant, 0.80 on fighter A
        _trade("F1-A", 1, 100, 10_000),  # after the bell: never read at the bell
        _trade("F2-A", -100, 5500),
    ],
    schema=TRADE_SCHEMA,
)


def test_price_is_the_volume_weighted_average_of_both_markets_in_the_window() -> None:
    row = price_at(LINKS, TRADES, _moments(("f1", 0))).row(0, named=True)
    assert row["p_market"] == pytest.approx((0.6 * 300 + 0.7 * 100 + 0.8 * 200) / 600)
    assert row["market_trades"] == 4


def test_price_never_reads_a_trade_after_the_moment() -> None:
    before = price_at(LINKS, TRADES, _moments(("f1", 0)))["p_market"][0]
    later = TRADES.filter(pl.col("created_ts") <= BELL)
    assert price_at(LINKS, later, _moments(("f1", 0)))["p_market"][0] == before


def test_quiet_market_falls_back_to_a_recent_last_trade_or_has_no_price() -> None:
    moments = _moments(("f2", 0), ("f2", 400), ("f1", -300), ("f2", -200))
    prices = price_at(LINKS, TRADES, moments)
    assert prices["fight_id"].to_list() == ["f2", "f2", "f1", "f2"]  # input order is kept
    # 100 s old: used. 500 s old: stale. 100 s old for f1 at -300: used. No trade yet: none.
    assert prices["p_market"].to_list() == [pytest.approx(0.55), None, pytest.approx(0.2), None]
    assert prices["market_trades"].to_list() == [0, 0, 0, 0]


def _scored() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"fight_id": "f1", "after_round": 1, "a_won": True, "p_stack": 0.6},
            {"fight_id": "f2", "after_round": 1, "a_won": False, "p_stack": 0.4},
            {"fight_id": "no_market", "after_round": 1, "a_won": True, "p_stack": 0.5},
        ],
        schema_overrides={"after_round": pl.Int32},
    )


def _round_times(next_start_s: float | None) -> pl.DataFrame:
    rows: list[Json] = [
        {"fight_id": fight, "round": 1, "start_ts": BELL - timedelta(seconds=300), "end_ts": BELL}
        for fight in ("f1", "f2", "no_market")
    ]
    if next_start_s is not None:
        start = BELL + timedelta(seconds=next_start_s)
        rows.append({"fight_id": "f1", "round": 2, "start_ts": start, "end_ts": None})
    return pl.DataFrame(
        rows,
        schema={"fight_id": pl.String, "round": pl.Int32, "start_ts": TS, "end_ts": TS},
    )


def test_market_prices_are_attached_per_offset_and_capped_at_the_next_round() -> None:
    trades = pl.DataFrame(
        [
            _trade("F1-A", -50, 5000),
            _trade("F1-A", -2, 6000),
            _trade("F1-A", 40, 7000),  # during the break
            _trade("F1-A", 58, 9900),  # the next round has started: must not be read
            _trade("F2-B", -1, 2500),
        ],
        schema=TRADE_SCHEMA,
    )
    timed = attach_market_prices(_scored(), _round_times(50), LINKS, trades, [-45, 0, 60])
    assert timed["fight_id"].to_list() == ["f1", "f2"]  # no Kalshi market: dropped
    f1 = timed.row(0, named=True)
    assert f1[market_column(-45)] == pytest.approx(0.50)
    assert f1[market_column(0)] == pytest.approx(0.60)
    assert f1[market_column(60)] == pytest.approx(0.70)  # read at +50 s, not +60 s
    f2 = timed.row(1, named=True)
    assert f2[market_column(-45)] is None
    assert f2[market_column(0)] == pytest.approx(0.75)


def test_a_round_logged_at_an_impossible_length_is_left_out() -> None:
    short = BELL - timedelta(seconds=120)
    times = _round_times(50).with_columns(
        start_ts=pl.when(pl.col("fight_id") == "f2")
        .then(pl.lit(short, dtype=TS))
        .otherwise(pl.col("start_ts"))
    )
    trades = pl.DataFrame([_trade("F1-A", -2, 6000), _trade("F2-B", -1, 2500)], schema=TRADE_SCHEMA)
    timed = attach_market_prices(_scored(), times, LINKS, trades, [0])
    assert timed["fight_id"].to_list() == ["f1"]  # f2's round was logged as two minutes


def test_blend_is_the_midpoint_in_log_odds() -> None:
    frame = pl.DataFrame({"p": [0.9, 0.5], "q": [0.1, 0.8]})
    blended = frame.select(blended=blend("p", "q"))["blended"].to_list()
    assert blended[0] == pytest.approx(0.5)
    assert blended[1] == pytest.approx(2 / 3)  # odds 1 and 4 average to odds 2


def test_a_nan_probability_is_no_pick() -> None:
    frame = pl.DataFrame({"p": [0.7, 0.3, 0.5, float("nan")], "a_won": [True, True, False, True]})
    picks = frame.select(correct("p").alias("pick"))["pick"].to_list()
    assert picks[:3] == [1.0, 0.0, 0.5]
    assert math.isnan(picks[3])
    assert math.isnan(frame.select(correct("p").mean().alias("acc"))["acc"][0])


def test_bootstrap_gap_resamples_whole_fights() -> None:
    rows = []
    for index in range(40):
        for after_round in (1, 2):
            rows.append(
                {
                    "fight_id": f"f{index}",
                    "after_round": after_round,
                    "a_won": True,
                    "good": 0.8,
                    "bad": 0.3 if index % 4 else 0.8,
                }
            )
    scored = pl.DataFrame(rows)
    gap, low, high = bootstrap_gap(scored, "good", "bad", correct)
    assert gap == pytest.approx(0.75)
    assert 0.5 < low < gap < high <= 1.0
    assert bootstrap_gap(scored, "good", "bad", correct) == (gap, low, high)  # seeded
    loss, loss_low, loss_high = bootstrap_gap(scored, "good", "bad", surprise)
    assert loss < 0 and loss_low < loss < loss_high < 0  # lower log-loss is better
    assert bootstrap_gap(scored, "good", "good", correct) == (0.0, 0.0, 0.0)


def test_anchor_gives_its_weight_to_the_column_that_carries_the_result() -> None:
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.05, 0.95, size=4000)
    scored = pl.DataFrame(
        {
            "a_won": rng.uniform(size=4000) < truth,
            "p_price": truth,  # the true probability
            "p_noise": rng.uniform(0.05, 0.95, size=4000),  # unrelated to the result
        }
    )
    weights = fit_anchor(scored, ["p_price", "p_noise"])
    assert weights[0] == pytest.approx(1.0, abs=0.1) and abs(weights[1]) < 0.1
    combined = scored.with_columns(p=anchored(["p_price", "p_noise"], weights.tolist()))
    assert np.abs((combined["p"] - combined["p_price"]).to_numpy()).max() < 0.05
    # No intercept: swapping the fighters flips the combined probability exactly.
    mirrored = scored.with_columns(p_price=1 - pl.col("p_price"), p_noise=1 - pl.col("p_noise"))
    flipped = mirrored.select(p=anchored(["p_price", "p_noise"], weights.tolist()))["p"]
    assert (combined["p"] + flipped).to_numpy() == pytest.approx(1.0)
