"""Kalshi trading fees, from the fee schedule effective 7 July 2026.

    fee = round_up(multiplier x rate x contracts x price x (1 - price))

The taker rate is 0.07 and the maker rate 0.0175. Makers pay only on series the
schedule lists with a maker multiplier; the UFC series are not listed, so resting
orders there are free.

Rounding: the schedule's text says fees round up to a centicent ($0.0001), but its
worked table rounds up to the cent. The default here follows the table, which is the
more expensive reading and so the pessimistic one for a backtest.
"""

from dataclasses import dataclass

from fightprob.markets.units import CENT_E4, COUNT_SCALE, PRICE_SCALE

TAKER_RATE_E4 = 700  # 0.07
MAKER_RATE_E4 = 175  # 0.0175

_RATE_SCALE = 10_000
# rate_e4 * count_e2 * price_e4 * (1 - price)_e4 divided by this is the fee in 1e-4 dollars
_DENOMINATOR = _RATE_SCALE * COUNT_SCALE * PRICE_SCALE


def quadratic_fee_e4(
    rate_e4: int, price_e4: int, count_e2: int, *, multiplier: int = 1, quantum_e4: int = CENT_E4
) -> int:
    """Fee in 1e-4 dollars for trading count_e2 contracts at price_e4."""
    if not 0 <= price_e4 <= PRICE_SCALE:
        raise ValueError(f"price_e4 must be within [0, {PRICE_SCALE}], got {price_e4}")
    if count_e2 < 0 or multiplier < 0 or quantum_e4 <= 0:
        raise ValueError("count and multiplier must be non-negative, quantum positive")
    numerator = multiplier * rate_e4 * count_e2 * price_e4 * (PRICE_SCALE - price_e4)
    quanta = -(-numerator // (_DENOMINATOR * quantum_e4))  # ceiling division
    return quanta * quantum_e4


@dataclass(frozen=True)
class FeeModel:
    """Fee multipliers for one market series."""

    taker_multiplier: int = 1
    maker_multiplier: int = 0
    quantum_e4: int = CENT_E4

    @classmethod
    def from_series(cls, fee_type: str, fee_multiplier: int | str) -> "FeeModel":
        """Build from the `fee_type` and `fee_multiplier` fields of Kalshi's series endpoint."""
        multiplier = int(fee_multiplier)
        if fee_type == "quadratic":
            return cls(taker_multiplier=multiplier, maker_multiplier=0)
        if fee_type == "quadratic_with_maker_fees":
            return cls(taker_multiplier=multiplier, maker_multiplier=multiplier)
        raise ValueError(f"unsupported fee_type {fee_type!r}")

    def taker_fee_e4(self, price_e4: int, count_e2: int) -> int:
        return quadratic_fee_e4(
            TAKER_RATE_E4,
            price_e4,
            count_e2,
            multiplier=self.taker_multiplier,
            quantum_e4=self.quantum_e4,
        )

    def maker_fee_e4(self, price_e4: int, count_e2: int) -> int:
        return quadratic_fee_e4(
            MAKER_RATE_E4,
            price_e4,
            count_e2,
            multiplier=self.maker_multiplier,
            quantum_e4=self.quantum_e4,
        )
