from decimal import Decimal

import pytest

from fightprob.edge.domain import (
    ConfigError,
    ExperimentConfig,
    FeeKind,
    FeeSchedule,
    FillPolicy,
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
