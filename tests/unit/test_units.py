import pytest

from fightprob.markets.units import count_e2, price_e4, to_scaled_int


def test_parses_kalshi_decimal_strings() -> None:
    assert price_e4("0.5200") == 5200
    assert price_e4("1.0000") == 10_000
    assert count_e2("2.79") == 279
    assert count_e2("2938354.78") == 293_835_478


def test_rejects_values_finer_than_the_scale() -> None:
    with pytest.raises(ValueError):
        to_scaled_int("0.00001", 10_000)
