import dataclasses
from datetime import datetime
from decimal import Decimal

import pytest
from edge_helpers import FREE, at, quote
from hypothesis import given
from hypothesis import strategies as st

from fightprob.edge.detect import detect, evaluate_pair, group_episodes
from fightprob.edge.domain import (
    CandidateObservation,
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


def test_episodes_group_consecutive_candidates_without_dropping_observations() -> None:
    def stream(*bids: tuple[int, str]) -> list[CandidateObservation]:
        quotes = [quote("A", 0, "99.90", "100.00")]
        quotes += [quote("B", ms, bid, "101") for ms, bid in bids]
        patient = dataclasses.replace(FREE, max_quote_age_ms=10**6, max_cross_venue_skew_ms=10**6)
        return [seen for seen in detect(quotes, patient) if seen.buy_venue_id == "A"]

    seen = stream(
        (100, "100.50"), (200, "100.70"), (300, "99.00"), (400, "100.40"), (3000, "100.40")
    )
    episodes = group_episodes(seen, gap_ms=1000)
    assert [(e.start, e.end, e.observations) for e in episodes] == [
        (at(100), at(300), 2),  # ended when the pair stopped qualifying
        (at(400), at(400), 1),  # not seen again within the gap
        (at(3000), at(3000), 1),
    ]
    assert episodes[0].peak_net_edge == Decimal("0.70") and episodes[0].duration_ms == 200
    assert len(seen) == 5  # grouping keeps every observation


prices = st.decimals(min_value="0.01", max_value="500", places=2)
sizes = st.decimals(min_value="0.01", max_value="1000", places=2)
bps = st.decimals(min_value=0, max_value=200, places=1)


@given(ask=prices, bid=prices, ask_size=sizes, bid_size=sizes, low=bps, extra=bps, cap=sizes)
def test_fees_never_raise_net_and_quantity_never_exceeds_any_limit(
    ask: Decimal, bid: Decimal, ask_size: Decimal, bid_size: Decimal, low: Decimal,
    extra: Decimal, cap: Decimal,
) -> None:  # fmt: skip
    buy = quote("A", 0, "0.01", str(ask), ask_size=str(ask_size))
    sell = quote("B", 0, str(bid), "999", bid_size=str(bid_size))
    cheap = dataclasses.replace(DEFAULT, buy_fee_bps=low, sell_fee_bps=low, max_quantity=cap)
    dear = dataclasses.replace(cheap, buy_fee_bps=low + extra, sell_fee_bps=low + extra)
    first, second = evaluate_pair(buy, sell, at(0), cheap), evaluate_pair(buy, sell, at(0), dear)
    assert first.quantity == min(ask_size, bid_size, cap)
    assert first.net_pnl is not None and second.net_pnl is not None
    assert second.net_pnl <= first.net_pnl
    smaller = dataclasses.replace(cheap, max_quantity=cap / 2)
    capped = evaluate_pair(buy, sell, at(0), smaller).quantity
    assert capped is not None and first.quantity is not None and capped <= first.quantity


def test_configuration_refuses_values_that_only_look_valid() -> None:
    for payload, field in (
        ({"allow_crossed": "false"}, "allow_crossed"),  # a non-empty string is truthy
        ({"latency_ms": 10**18}, "latency_ms"),
        ({"episode_gap_ms": 10**18}, "episode_gap_ms"),
        ({"venue_fees": {"KALSHI": {"kind": "QUADRATIC", "rate": "NaN"}}}, "venue_fees.KALSHI"),
        (
            {"venue_fees": {"KALSHI": {"kind": "QUADRATIC", "rate": "Infinity"}}},
            "venue_fees.KALSHI",
        ),
    ):
        with pytest.raises(ConfigError) as caught:
            ExperimentConfig.from_json(payload)
        assert set(caught.value.errors) == {field}
    assert ExperimentConfig.from_json({"allow_crossed": True}).allow_crossed is True
