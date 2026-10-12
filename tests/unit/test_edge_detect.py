import dataclasses
from datetime import datetime
from decimal import Decimal

import pytest
from edge_helpers import FREE, at, quote

from fightprob.edge.detect import detect, evaluate_pair
from fightprob.edge.domain import (
    ConfigError,
    Decision,
    ExperimentConfig,
    FeeKind,
    FeeSchedule,
    FillPolicy,
    QualityFlag,
    Quote,
    ReasonCode,
    jsonable,
)

DEFAULT = ExperimentConfig()


def test_default_configuration_is_the_documented_one_and_round_trips_as_json() -> None:
    assert (DEFAULT.max_quote_age_ms, DEFAULT.max_cross_venue_skew_ms, DEFAULT.latency_ms) == (
        2000,
        500,
        100,
    )
    assert (DEFAULT.max_quantity, DEFAULT.buy_fee_bps, DEFAULT.min_net_edge) == (
        Decimal(10),
        Decimal(2),
        Decimal("0.01"),
    )
    assert DEFAULT.fill_policy is FillPolicy.DISPLAYED_TOP_OF_BOOK
    payload = {
        "max_quantity": "2.5",
        "latency_ms": 250,
        "fill_policy": "DEPTH_AWARE",
        "venue_fees": {"KALSHI": {"kind": "QUADRATIC", "rate": "0.07", "quantum": "0.01"}},
    }
    config = ExperimentConfig.from_json(payload)
    assert config.max_quantity == Decimal("2.5") and config.latency_ms == 250
    assert ExperimentConfig.from_json(config.to_json()) == config
    assert config.to_json()["max_quantity"] == "2.5"  # decimals travel as strings


def test_invalid_configuration_is_refused_field_by_field_with_a_stable_code() -> None:
    with pytest.raises(ConfigError) as caught:
        ExperimentConfig.from_json(
            {
                "max_quote_age_ms": -1,
                "max_quantity": "0",
                "buy_fee_bps": "abc",
                "fill_policy": "MAGIC",
                "latency_ms": "100",
                "leverage": 3,
            }
        )
    assert caught.value.code == "INVALID_CONFIG"
    assert set(caught.value.errors) == {
        "max_quote_age_ms", "max_quantity", "buy_fee_bps", "fill_policy", "latency_ms", "leverage",
    }  # fmt: skip


def test_fee_schedules_follow_their_formulas() -> None:
    bps = FeeSchedule(FeeKind.BPS, Decimal(2))
    assert bps.fee(Decimal("100.10"), Decimal(5)) == Decimal("0.1001")
    kalshi = FeeSchedule(FeeKind.QUADRATIC, Decimal("0.07"), Decimal("0.01"))
    assert kalshi.fee(Decimal("0.50"), Decimal(100)) == Decimal("1.75")
    assert kalshi.fee(Decimal("0.52"), Decimal(3)) == Decimal("0.06")  # 0.052416 rounds up
    assert kalshi.fee(Decimal("0.48"), Decimal(3)) == kalshi.fee(Decimal("0.52"), Decimal(3))


def test_candidate_costs_follow_the_documented_formulas() -> None:
    buy, sell = quote("A", 0, "99.90", "100.00", ask_size=5), quote("B", 100, "100.10", "100.20", 8)
    seen = evaluate_pair(buy, sell, at(100), DEFAULT)
    assert seen.decision is Decision.COST_ADJUSTED_CANDIDATE
    assert seen.quantity == 5  # min(ask size 5, bid size 8, max quantity 10)
    assert seen.gross_pnl == Decimal("0.50")
    assert (seen.buy_fee, seen.sell_fee) == (Decimal("0.10"), Decimal("0.1001"))
    assert (seen.buy_slippage, seen.sell_slippage) == (Decimal("0.05"), Decimal("0.05005"))
    assert seen.net_pnl == Decimal("0.19985")
    assert seen.net_pnl == Decimal("0.50") - Decimal("0.10") - Decimal("0.1001") - Decimal(
        "0.05"
    ) - Decimal("0.05005")
    assert seen.net_edge_per_unit == Decimal("0.03997")
    assert (seen.buy_quote_id, seen.sell_quote_id) == (buy.quote_id, sell.quote_id)
    assert jsonable(seen)["net_pnl"] == "0.19985"


def test_classification_boundaries() -> None:
    buy = quote("A", 0, "99", "100.00")
    exactly = evaluate_pair(buy, quote("B", 0, "100.01", "101"), at(0), FREE)
    assert exactly.net_edge_per_unit == FREE.min_net_edge
    assert exactly.decision is Decision.COST_ADJUSTED_CANDIDATE
    stricter = dataclasses.replace(FREE, min_net_edge=Decimal("0.010001"))
    assert evaluate_pair(buy, quote("B", 0, "100.01", "101"), at(0), stricter).decision is (
        Decision.COST_ERASED_EDGE
    )
    for bid in ("100.00", "99.99"):  # ask >= bid: nothing to capture
        flat = evaluate_pair(buy, quote("B", 0, bid, "101"), at(0), FREE)
        assert flat.decision is Decision.NO_POSITIVE_GROSS_SPREAD
    costly = evaluate_pair(buy, quote("B", 0, "100.05", "101"), at(0), DEFAULT)
    assert costly.decision is Decision.COST_ERASED_EDGE and costly.gross_pnl == Decimal("0.50")


def test_pairs_failing_a_quality_check_are_rejected_with_every_reason() -> None:
    buy, sell = quote("A", 0, "99", "100"), quote("B", 0, "101", "102")

    def reasons(
        first: Quote, second: Quote, now: datetime, config: ExperimentConfig = DEFAULT
    ) -> set[ReasonCode]:
        seen = evaluate_pair(first, second, now, config)
        assert (seen.decision is Decision.REJECTED_DATA_QUALITY) == bool(seen.reason_codes)
        assert seen.net_pnl is None or not seen.reason_codes
        return set(seen.reason_codes)

    assert reasons(buy, sell, at(2000)) == set()  # exactly at the age limit
    assert reasons(buy, sell, at(2001)) == {ReasonCode.STALE_QUOTE}
    assert reasons(buy, quote("B", 500, "101", "102"), at(500)) == set()  # exactly at the skew
    assert reasons(buy, quote("B", 501, "101", "102"), at(501)) == {ReasonCode.TIME_SKEW_TOO_LARGE}
    assert reasons(quote("A", 0, "99", None), sell, at(0)) == {ReasonCode.MISSING_EXECUTABLE_SIDE}
    assert reasons(buy, quote("B", 0, "101", "102", bid_size=0), at(0)) == {
        ReasonCode.MISSING_EXECUTABLE_SIDE
    }
    assert reasons(buy, quote("B", 0, "101", "102", bid_size=None), at(0)) == {
        ReasonCode.MISSING_EXECUTABLE_SIDE
    }
    assert reasons(buy, quote("B", 0, "101", "102", currency="EUR"), at(0)) == {
        ReasonCode.CURRENCY_MISMATCH
    }
    crossed = quote("B", 0, "103", "102", flags=[QualityFlag.CROSSED_BOOK])
    assert reasons(buy, crossed, at(0)) == {ReasonCode.CROSSED_BOOK}
    allowed = dataclasses.replace(DEFAULT, allow_crossed=True)
    assert reasons(buy, crossed, at(0), allowed) == set()
    late = quote("B", 2600, "101", "102")
    assert reasons(buy, late, at(2600)) == {ReasonCode.STALE_QUOTE, ReasonCode.TIME_SKEW_TOO_LARGE}


def test_detector_compares_both_directions_using_only_the_latest_quote_per_venue() -> None:
    quotes = [
        quote("A", 0, "99.90", "100.00"),
        quote("B", 10, "100.50", "100.60"),  # A -> B is a candidate
        quote("B", 20, "99.95", "100.05"),  # B requotes: the candidate is gone
        quote("C", 30, "99.00", "99.10", instrument="Y"),  # another instrument: never paired
    ]
    seen = list(detect(reversed(quotes), FREE))  # input order does not matter
    assert [(o.buy_venue_id, o.sell_venue_id, o.decision) for o in seen] == [
        ("B", "A", Decision.NO_POSITIVE_GROSS_SPREAD),
        ("A", "B", Decision.COST_ADJUSTED_CANDIDATE),
        ("B", "A", Decision.NO_POSITIVE_GROSS_SPREAD),
        ("A", "B", Decision.NO_POSITIVE_GROSS_SPREAD),
    ]
