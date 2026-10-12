"""Fixed-point units for prices and contract counts.

Kalshi quotes prices as 4-decimal dollar strings and sizes as 2-decimal contract
strings. Everything downstream works on integers so fee and P&L arithmetic is exact.
"""

from decimal import Decimal

PRICE_SCALE = 10_000  # 1 unit = $0.0001
COUNT_SCALE = 100  # 1 unit = 0.01 contract

DOLLAR_E4 = PRICE_SCALE
CENT_E4 = PRICE_SCALE // 100


def to_scaled_int(value: str | int | float, scale: int) -> int:
    """Convert a decimal string such as "0.5200" to an integer number of 1/scale units."""
    scaled = Decimal(str(value)) * scale
    if scaled != scaled.to_integral_value():
        raise ValueError(f"{value!r} is not a whole number of 1/{scale} units")
    return int(scaled)


def price_e4(value: str | int | float) -> int:
    return to_scaled_int(value, PRICE_SCALE)


def count_e2(value: str | int | float) -> int:
    return to_scaled_int(value, COUNT_SCALE)
