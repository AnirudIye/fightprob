import pytest
from hypothesis import given
from hypothesis import strategies as st

from fightprob.markets.fees import TAKER_RATE_E4, FeeModel, quadratic_fee_e4
from fightprob.markets.units import CENT_E4, PRICE_SCALE

# Kalshi fee schedule (effective 7 July 2026), general trading fees table:
# price in cents -> (fee for 1 contract, fee for 100 contracts), both in cents.
PUBLISHED_TAKER_FEES = {
    1: (1, 7), 5: (1, 34), 10: (1, 63), 15: (1, 90), 20: (2, 112), 25: (2, 132),
    30: (2, 147), 35: (2, 160), 40: (2, 168), 45: (2, 174), 50: (2, 175), 55: (2, 174),
    60: (2, 168), 65: (2, 160), 70: (2, 147), 75: (2, 132), 80: (2, 112), 85: (1, 90),
    90: (1, 63), 95: (1, 34), 99: (1, 7),
}  # fmt: skip

prices = st.integers(min_value=0, max_value=PRICE_SCALE)
counts = st.integers(min_value=0, max_value=10_000_000)


@pytest.mark.parametrize(("price_cents", "expected"), PUBLISHED_TAKER_FEES.items())
def test_taker_fee_matches_published_table(price_cents: int, expected: tuple[int, int]) -> None:
    model = FeeModel()
    price = price_cents * CENT_E4
    assert model.taker_fee_e4(price, 100) == expected[0] * CENT_E4
    assert model.taker_fee_e4(price, 100 * 100) == expected[1] * CENT_E4


def test_ufc_series_charges_takers_only() -> None:
    model = FeeModel.from_series("quadratic", "1")
    assert model.taker_fee_e4(5000, 100) == 200
    assert model.maker_fee_e4(5000, 100) == 0


def test_maker_fee_series() -> None:
    model = FeeModel.from_series("quadratic_with_maker_fees", 1)
    # 0.0175 x 100 contracts x 0.5 x 0.5 = $0.4375, rounded up to the cent
    assert model.maker_fee_e4(5000, 100 * 100) == 4400


def test_unknown_fee_type_is_rejected() -> None:
    with pytest.raises(ValueError):
        FeeModel.from_series("flat", 1)


@given(price=prices, count=counts)
def test_fee_is_never_below_the_exact_amount_nor_a_full_cent_above(price: int, count: int) -> None:
    fee = quadratic_fee_e4(TAKER_RATE_E4, price, count)
    exact_times_denominator = TAKER_RATE_E4 * count * price * (PRICE_SCALE - price)
    denominator = 10_000 * 100 * PRICE_SCALE
    assert fee * denominator >= exact_times_denominator
    assert (fee - CENT_E4) * denominator < exact_times_denominator or fee == 0
    assert fee % CENT_E4 == 0


@given(price=prices, count=counts)
def test_fee_is_symmetric_in_price(price: int, count: int) -> None:
    assert quadratic_fee_e4(TAKER_RATE_E4, price, count) == quadratic_fee_e4(
        TAKER_RATE_E4, PRICE_SCALE - price, count
    )


@given(price=prices, count=counts, extra=counts)
def test_fee_never_falls_as_size_grows(price: int, count: int, extra: int) -> None:
    assert quadratic_fee_e4(TAKER_RATE_E4, price, count + extra) >= quadratic_fee_e4(
        TAKER_RATE_E4, price, count
    )


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        quadratic_fee_e4(TAKER_RATE_E4, PRICE_SCALE + 1, 100)
    with pytest.raises(ValueError):
        quadratic_fee_e4(TAKER_RATE_E4, 5000, -1)
