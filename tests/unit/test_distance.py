from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from fightprob.eval import distance as dist
from fightprob.markets.tape import TRADE_SCHEMA

BELL = datetime(2026, 5, 2, 2, 0, tzinfo=UTC)
TS = pl.Datetime("us", "UTC")


def _trade(seconds: float, yes_price: float, count: int, bought_yes: bool) -> dict[str, object]:
    return {
        "trade_id": f"t{seconds}{yes_price}", "ticker": "KXUFCDISTANCE-26MAY02ABCDEF-Y",
        "created_ts": BELL + timedelta(seconds=seconds), "yes_price_e4": round(yes_price * 1e4),
        "count_e2": count * 100, "taker_book_side": "bid" if bought_yes else "ask",
        "taker_outcome_side": "yes", "is_block_trade": False,
    }  # fmt: skip


def _links() -> pl.DataFrame:
    markets = pl.DataFrame(
        {
            "ticker": ["KXUFCDISTANCE-26MAY02ABCDEF-Y", "KXUFCDISTANCE-26MAY02ZZZZZZ-Y"],
            "event_ticker": ["KXUFCDISTANCE-26MAY02ABCDEF", "KXUFCDISTANCE-26MAY02ZZZZZZ"],
        }
    )
    winners = pl.DataFrame({"fight_id": ["f1"], "event_ticker": ["KXUFCFIGHT-26MAY02ABCDEF"]})
    return dist.link_markets(markets, winners)


def test_a_distance_market_is_linked_by_the_winner_market_s_event_code() -> None:
    links = _links()
    assert links.to_dicts() == [{"ticker": "KXUFCDISTANCE-26MAY02ABCDEF-Y", "fight_id": "f1"}]


def test_buying_yes_is_buying_the_distance_and_buying_no_a_finish() -> None:
    trades = pl.DataFrame(
        [_trade(10, 0.60, 5, bought_yes=True), _trade(20, 0.60, 3, bought_yes=False)],
        schema=TRADE_SCHEMA,
    )
    offers = dist.asks(trades, _links())
    assert offers["side"].to_list() == ["a", "b"]
    assert offers["price_e4"].to_list() == [6000, 4000]
    assert dist.prints(trades, _links())["price_a_e4"].to_list() == [6000, 6000]


def test_only_decisions_and_finishes_count_and_decisions_went_the_distance() -> None:
    fights = pl.DataFrame(
        {
            "fight_id": ["f1", "f2", "f3"],
            "event_date": [date(2026, 5, 1)] * 3,
            "method_class": ["decision", "ko_tko", "other"],
        }
    )
    round_times = pl.DataFrame(
        {"fight_id": ["f1", "f2", "f3"], "round": [1, 1, 1], "start_ts": [BELL] * 3,
         "end_ts": [BELL + timedelta(minutes=5)] * 3},
        schema_overrides={"start_ts": TS, "end_ts": TS},
    )  # fmt: skip
    settled = dist.outcomes(fights, round_times).sort("fight_id")
    assert settled.select("fight_id", "a_won").rows() == [("f1", True), ("f2", False)]


def test_calibration_buckets_the_price() -> None:
    frame = pl.DataFrame({"price": [0.25, 0.30, 0.65], "went": [True, False, True]})
    table = dist.calibration(frame, "price", "went")
    assert table["n"].to_list() == [2, 1]
    assert table["went"].to_list() == [0.5, 1.0]


def test_a_signal_needs_the_model_far_enough_above_the_market() -> None:
    timed = pl.DataFrame(
        {"fight_id": ["f1", "f2"], "ts": [BELL, BELL], "p_distance": [0.80, 0.55],
         "p_market": [0.60, 0.50]},
        schema_overrides={"ts": TS},
    )  # fmt: skip
    (signal,) = dist.signals(timed, gap=0.10)
    assert (signal["fight_id"], signal["side"], signal["seen"]) == ("f1", "a", 0.60)


def test_a_capped_take_stops_at_the_cap_and_settles() -> None:
    offers = pl.DataFrame(
        {
            "fight_id": ["f1"] * 4,
            "ts": [BELL + timedelta(seconds=s) for s in (1, 10, 20, 400)],
            "side": ["a", "a", "a", "a"],
            "price_e4": [6000, 6100, 6000, 6000],
            "size_e2": [100_00, 300_00, 500_00, 500_00],
        },
        schema_overrides={"ts": TS},
    )  # before the order arrives, two inside the window, one after it
    settled = pl.DataFrame({"fight_id": ["f1"], "event_date": [date(2026, 5, 1)], "a_won": [True]})
    signal = {"fight_id": "f1", "ts": BELL, "venue": "kalshi", "side": "a", "seen": 0.60}
    (row,) = dist.capped_takes([signal], offers, settled, cap=300.0).iter_rows(named=True)
    # $183 from the trade at 0.61 (300 contracts), then $117 more at 0.60 (195 contracts).
    assert row["contracts"] == pytest.approx(300 + 117 / 0.60)
    assert row["cost"] > 300.0  # fees on top
    assert row["pnl"] == pytest.approx(row["contracts"] - row["cost"])
