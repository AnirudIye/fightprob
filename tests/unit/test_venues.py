from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
import pytest

from fightprob.eval.market import attach_prices, timed_checkpoints, venue_column
from fightprob.eval.venues import (
    agreement,
    all_agree,
    attach_venue_prices,
    fight_timeline,
    prefight_prices,
)
from fightprob.markets.inplay import kalshi_prints, polymarket_prints, price_from_prints
from fightprob.markets.polymarket_tape import TRADE_SCHEMA as POLYMARKET_SCHEMA
from fightprob.markets.tape import TRADE_SCHEMA as KALSHI_SCHEMA

Json = dict[str, Any]
BELL = datetime(2026, 10, 11, 2, 0, tzinfo=UTC)
TS = pl.Datetime("us", "UTC")
KALSHI_LINKS = pl.DataFrame([{"fight_id": "f1", "ticker_a": "F1-A", "ticker_b": "F1-B"}])
POLYMARKET_LINKS = pl.DataFrame(
    [
        {"fight_id": "f1", "slug": "one", "first_is_a": True},
        {"fight_id": "f2", "slug": "two", "first_is_a": False},
    ]
)


def _kalshi(ticker: str, seconds: float, price_e4: int, count_e2: int = 100) -> Json:
    return {
        "trade_id": f"{ticker}{seconds}", "ticker": ticker,
        "created_ts": BELL + timedelta(seconds=seconds), "yes_price_e4": price_e4,
        "count_e2": count_e2, "taker_book_side": "bid", "taker_outcome_side": "yes",
        "is_block_trade": False,
    }  # fmt: skip


def _polymarket(slug: str, seconds: float, outcome: int, price_e4: int, size_e2: int = 100) -> Json:
    return {
        "slug": slug, "ts": BELL + timedelta(seconds=seconds), "outcome_index": outcome,
        "taker_bought": True, "price_e4": price_e4, "size_e2": size_e2,
    }  # fmt: skip


def _moments(*rows: tuple[str, float]) -> pl.DataFrame:
    return pl.DataFrame(
        [{"fight_id": fight, "ts": BELL + timedelta(seconds=seconds)} for fight, seconds in rows],
        schema={"fight_id": pl.String, "ts": TS},
    )


def test_polymarket_prints_are_turned_to_fighter_a() -> None:
    trades = pl.DataFrame(
        [
            _polymarket("one", -3, 0, 6000),  # first outcome is A: 0.60 on A
            _polymarket("one", -2, 1, 3000),  # the other outcome at 0.30: 0.70 on A
            _polymarket("two", -1, 0, 2000),  # first outcome is B: 0.80 on A
            _polymarket("unlinked", -1, 0, 5000),
        ],
        schema=POLYMARKET_SCHEMA,
    )
    prints = polymarket_prints(POLYMARKET_LINKS, trades).sort("ts")
    assert prints["fight_id"].to_list() == ["f1", "f1", "f2"]
    assert prints["price_a_e4"].to_list() == [6000, 7000, 8000]


def test_both_venues_are_priced_the_same_way_and_report_the_age_of_the_price() -> None:
    kalshi = kalshi_prints(
        KALSHI_LINKS,
        pl.DataFrame([_kalshi("F1-A", -4, 6000), _kalshi("F1-B", -1, 3000)], schema=KALSHI_SCHEMA),
    )
    polymarket = polymarket_prints(
        POLYMARKET_LINKS,
        pl.DataFrame(
            [_polymarket("one", -40, 0, 5800), _polymarket("one", 3, 0, 9900)],
            schema=POLYMARKET_SCHEMA,
        ),
    )
    at_bell = _moments(("f1", 0))
    first = price_from_prints(kalshi, at_bell).row(0, named=True)
    assert first["p_market"] == pytest.approx(0.65) and first["price_age_s"] == pytest.approx(1.0)
    # No print in the window: the last one stands, and its age is reported.
    second = price_from_prints(polymarket, at_bell).row(0, named=True)
    assert second["p_market"] == pytest.approx(0.58) and second["market_trades"] == 0
    assert second["price_age_s"] == pytest.approx(40.0)
    stale = price_from_prints(polymarket, at_bell, max_staleness=timedelta(seconds=30))
    assert stale["p_market"][0] is None and stale["price_age_s"][0] is None


def _scored() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"fight_id": "f1", "after_round": 1, "a_won": True, "p_stack": 0.7},
            {"fight_id": "f2", "after_round": 1, "a_won": False, "p_stack": 0.4},
            {"fight_id": "f3", "after_round": 1, "a_won": True, "p_stack": 0.5},
        ],
        schema_overrides={"after_round": pl.Int32},
    )


def _round_times(lengths: dict[str, float]) -> pl.DataFrame:
    rows: list[Json] = [
        {"fight_id": fight, "round": 1, "start_ts": BELL - timedelta(seconds=length),
         "end_ts": BELL}
        for fight, length in lengths.items()
    ]  # fmt: skip
    rows.append(
        {"fight_id": "f1", "round": 2, "start_ts": BELL + timedelta(seconds=50), "end_ts": None}
    )
    return pl.DataFrame(
        rows, schema={"fight_id": pl.String, "round": pl.Int32, "start_ts": TS, "end_ts": TS}
    )


def test_checkpoints_with_an_impossible_round_length_can_be_dropped() -> None:
    times = _round_times({"f1": 301, "f2": 120, "f3": 900})
    assert timed_checkpoints(_scored(), times).height == 3
    kept = timed_checkpoints(_scored(), times, plausible_rounds=True)
    assert kept["fight_id"].to_list() == ["f1"]
    assert kept["next_start_ts"][0] == BELL + timedelta(seconds=50)


def test_an_unlogged_next_round_is_taken_to_start_a_minute_after_the_bell() -> None:
    times = _round_times({"f1": 300, "f2": 300}).filter(pl.col("round") == 1)
    timed = timed_checkpoints(_scored(), times).sort("fight_id")
    assert timed["next_start_ts"].to_list() == [BELL + timedelta(seconds=60)] * 2
    prints = kalshi_prints(
        KALSHI_LINKS,
        pl.DataFrame([_kalshi("F1-A", -2, 6000), _kalshi("F1-A", 65, 9900)], schema=KALSHI_SCHEMA),
    )
    # Read at +60 s, not +90 s, so the 0.99 print from inside the next round is not seen.
    priced = attach_prices(timed, prints, [90]).filter(pl.col("fight_id") == "f1")
    assert priced[venue_column("market", 90)][0] == pytest.approx(0.60)


def test_venue_prices_are_attached_side_by_side_with_nulls_where_a_venue_is_quiet() -> None:
    prints = {
        "kalshi": kalshi_prints(
            KALSHI_LINKS,
            pl.DataFrame(
                [_kalshi("F1-A", -2, 6000), _kalshi("F1-A", 55, 9900)], schema=KALSHI_SCHEMA
            ),
        ),
        "polymarket": polymarket_prints(
            POLYMARKET_LINKS,
            pl.DataFrame(
                [_polymarket("one", -1, 0, 6400), _polymarket("two", 20, 1, 2500)],
                schema=POLYMARKET_SCHEMA,
            ),
        ),
    }
    timed = attach_venue_prices(
        _scored(), _round_times({"f1": 300, "f2": 300, "f3": 300}), prints, [0, 60]
    ).sort("fight_id")
    assert timed["fight_id"].to_list() == ["f1", "f2", "f3"]
    f1, f2, f3 = timed.rows(named=True)
    assert f1[venue_column("kalshi", 0)] == pytest.approx(0.60)
    assert f1[venue_column("polymarket", 0)] == pytest.approx(0.64)
    # Read at +50 s, when the next round starts, so the 0.99 print at +55 s is not seen.
    assert f1[venue_column("kalshi", 60)] == pytest.approx(0.60)
    assert f2[venue_column("kalshi", 60)] is None  # no Kalshi market for this fight
    assert f2[venue_column("polymarket", 0)] is None  # nothing has traded yet
    assert f2[venue_column("polymarket", 60)] == pytest.approx(0.25)
    assert f3[venue_column("polymarket", 60)] is None

    again = attach_prices(
        timed_checkpoints(_scored(), _round_times({"f1": 300})), prints["kalshi"], [0]
    )
    assert again[venue_column("market", 0)][0] == pytest.approx(0.60)


def test_agreement_counts_shared_picks_and_gaps() -> None:
    scored = pl.DataFrame(
        {"m": [0.70, 0.40, 0.55, 0.20], "k": [0.72, 0.60, 0.61, 0.21], "p": [0.80, 0.62, 0.45, 0.2]}
    )
    table = {
        row["pair"]: row
        for row in agreement(scored, {"model": "m", "K": "k", "P": "p"}).rows(named=True)
    }
    assert table["model / K"]["same_pick"] == pytest.approx(0.75)
    assert table["model / K"]["mean_gap"] == pytest.approx((0.02 + 0.20 + 0.06 + 0.01) / 4)
    assert table["model / K"]["over_5_points"] == pytest.approx(0.5)
    assert table["K / P"]["over_10_points"] == pytest.approx(0.25)
    assert scored.select(all_agree(["m", "k", "p"]))["m"].to_list() == [True, False, False, True]


def test_prefight_price_is_the_average_over_the_hour_before_the_cutoff() -> None:
    prints = {
        "kalshi": pl.DataFrame(
            {
                "fight_id": ["f1"] * 3,
                "ts": [BELL - timedelta(minutes=m) for m in (90, 30, 10)],
                "price_a_e4": [1000, 5000, 6000],
                "size_e2": [100, 100, 300],
            },
            schema_overrides={"ts": TS},
        ),
        "polymarket": pl.DataFrame(
            {"fight_id": ["f1"], "ts": [BELL + timedelta(seconds=1)], "price_a_e4": [9000],
             "size_e2": [100]},
            schema_overrides={"ts": TS},
        ),
    }  # fmt: skip
    row = prefight_prices(_moments(("f1", 0)), prints).row(0, named=True)
    assert row["p_kalshi_prefight"] == pytest.approx((0.5 * 100 + 0.6 * 300) / 400)
    assert row["p_polymarket_prefight"] is None  # its only trade came after the cutoff


def test_fight_timeline_lists_rounds_in_order() -> None:
    timed = pl.DataFrame(
        {
            "after_round": [2, 1],
            "p_stack": [0.6, 0.5],
            venue_column("kalshi", 30): [0.7, 0.55],
            venue_column("polymarket", 30): [None, 0.56],
        }
    )
    assert fight_timeline(timed, 30) == [
        {"after_round": 1, "model": 0.5, "kalshi": 0.55, "polymarket": 0.56},
        {"after_round": 2, "model": 0.6, "kalshi": 0.7, "polymarket": None},
    ]
