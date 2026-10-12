from datetime import UTC, date, datetime, timedelta
from typing import Any

import polars as pl
import pytest

from fightprob.data.names import char_dice, pair_key
from fightprob.markets.prior import link_kalshi, prefight_prices
from fightprob.markets.tape import TRADE_SCHEMA

Json = dict[str, Any]
CLOSE = datetime(2026, 10, 11, 3, 0, tzinfo=UTC)
DAY = date(2026, 10, 10)


def _fight(fight_id: str, a: str, b: str, day: date = DAY, outcome: str = "a") -> Json:
    return {
        "fight_id": fight_id,
        "event_date": day,
        "fighter_a": a,
        "fighter_b": b,
        "pair_key": pair_key(a, b),
        "outcome": outcome,
        "end_round": 3,
        "end_time_s": 300,
    }


def _event(code: str, a: str, b: str, day: date = DAY) -> Json:
    ticker = f"KXUFCFIGHT-26OCT10{code}"
    return {
        "event_ticker": ticker,
        "event_date": day,
        "fighter_a": a,
        "fighter_b": b,
        "ticker_a": f"{ticker}-A",
        "ticker_b": f"{ticker}-B",
        "close_ts": CLOSE,
    }


def test_char_dice_ignores_word_order_and_spacing() -> None:
    assert char_dice("Yadong Song", "Song Yadong") == 1.0
    assert char_dice("Su Mudaerji", "Sumudaerji") == 1.0
    assert char_dice("Brendan Allen", "Chris Duncan") < 0.6


def test_link_uses_full_names_then_family_names_then_letters() -> None:
    fights = pl.DataFrame(
        [
            _fight("full", "Brendan Allen", "Chris Duncan"),
            _fight("family", "Khalil Rountree Jr.", "Jiri Prochazka"),
            _fight("letters", "Wang Cong", "Eduarda Moura"),
            _fight("wrong_day", "Nate Diaz", "Mike Perry", date(2026, 5, 16)),
        ]
    )
    kalshi = pl.DataFrame(
        [
            _event("ALLDUN", "Brendan Allen", "Chris Duncan"),
            # Kalshi lists alphabetically by ticker, so its first fighter can be fighter B.
            _event("PROROU", "Jiri Prochazka", "Khalil Rountree"),
            _event("WANMOU", "Eduarda Moura", "Cong Wang"),
            _event("DIAPER", "Nate Diaz", "Mike Perry"),  # same names, months apart
            _event("NOBODY", "Francis Ngannou", "Philipe Lins"),  # not in the fight table
        ]
    )
    linked = {row["fight_id"]: row for row in link_kalshi(fights, kalshi).iter_rows(named=True)}
    assert set(linked) == {"full", "family", "letters"}
    assert linked["full"]["match"] == "full_name"
    assert linked["full"]["ticker_a"].endswith("ALLDUN-A")
    assert linked["family"]["match"] == "last_name"
    assert linked["family"]["ticker_a"].endswith("PROROU-B")  # Rountree is Kalshi's second
    assert linked["letters"]["match"] == "letters"
    assert linked["letters"]["ticker_a"].endswith("WANMOU-B")


def _trade(ticker: str, when: datetime, price_e4: int, count_e2: int = 100) -> Json:
    return {
        "trade_id": f"{ticker}-{when.isoformat()}-{price_e4}",
        "ticker": ticker,
        "created_ts": when,
        "yes_price_e4": price_e4,
        "count_e2": count_e2,
        "taker_book_side": "bid",
        "taker_outcome_side": "yes",
        "is_block_trade": False,
    }


def test_prefight_price_uses_only_trades_safely_before_the_first_bell() -> None:
    fights = pl.DataFrame([_fight("f1", "Brendan Allen", "Chris Duncan")])
    links = link_kalshi(fights, pl.DataFrame([_event("ALLDUN", "Brendan Allen", "Chris Duncan")]))
    ticker_a, ticker_b = links["ticker_a"][0], links["ticker_b"][0]

    # Three five-minute rounds with two breaks: 17 minutes from first bell to last.
    resolved = CLOSE - timedelta(minutes=45)  # the market stayed open long after the result
    bell = resolved - timedelta(minutes=17)
    trades = pl.DataFrame(
        [
            _trade(ticker_a, bell - timedelta(minutes=40), 6000, 300),  # counted
            _trade(ticker_b, bell - timedelta(minutes=30), 3000, 100),  # counted, as 0.70 on A
            _trade(ticker_a, bell - timedelta(hours=3), 2000),  # too early for the window
            _trade(ticker_a, bell - timedelta(minutes=5), 9500),  # inside the safety margin
            _trade(ticker_a, bell + timedelta(minutes=10), 8500),  # in-fight
            _trade(ticker_a, resolved, 8900),  # last trade under 0.90: the fight is decided
            _trade(ticker_a, resolved + timedelta(minutes=5), 9900),
        ],
        schema=TRADE_SCHEMA,
    )
    row = prefight_prices(links, fights, trades).row(0, named=True)
    assert row["resolved_ts"] == resolved
    # Measured from the close alone the cutoff would fall after the fight had ended;
    # the tape-based estimate is earlier and wins.
    assert row["cutoff_ts"] == bell - timedelta(minutes=15)
    assert row["kalshi_prior_trades"] == 2
    assert row["kalshi_prior_a"] == pytest.approx((0.60 * 300 + 0.70 * 100) / 400)


def test_fight_without_trades_in_the_window_has_no_prior() -> None:
    fights = pl.DataFrame([_fight("f1", "Brendan Allen", "Chris Duncan")])
    links = link_kalshi(fights, pl.DataFrame([_event("ALLDUN", "Brendan Allen", "Chris Duncan")]))
    row = prefight_prices(links, fights, pl.DataFrame([], schema=TRADE_SCHEMA)).row(0, named=True)
    assert row["kalshi_prior_a"] is None
    assert row["kalshi_prior_trades"] == 0
