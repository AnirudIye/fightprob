"""Order books from both venues as one thing: the prices at which a fighter can be bought.

A ladder is a list of levels, cheapest first. Each level is the price to pay for one
contract that settles at $1 if the fighter wins, and how many are offered at that price.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Any

from fightprob.markets.units import COUNT_SCALE, PRICE_SCALE, price_e4

Json = dict[str, Any]


@dataclass(frozen=True)
class Level:
    price_e4: int  # price per contract, in 1e-4 dollars
    size_e2: int  # contracts offered, in 1e-2 contracts


def _size_e2(value: str | float) -> int:
    """Size rounded down to 1e-2 contracts, so depth is never overstated."""
    return int((Decimal(str(value)) * COUNT_SCALE).to_integral_value(rounding=ROUND_FLOOR))


def _ladder(levels: list[Level]) -> list[Level]:
    merged: dict[int, int] = {}
    for level in levels:
        if level.size_e2 > 0 and 0 < level.price_e4 < PRICE_SCALE:
            merged[level.price_e4] = merged.get(level.price_e4, 0) + level.size_e2
    return [Level(price, size) for price, size in sorted(merged.items())]


def kalshi_buy_ladder(own_book: Json, opponent_book: Json) -> list[Level]:
    """Prices at which a fighter can be bought on Kalshi.

    Kalshi lists one market per fighter and shows only resting bids. A fighter can be
    bought two ways: YES in their own market, which trades against the NO bids there at
    one dollar minus the bid; or NO in the opponent's market, which trades against the
    YES bids there the same way. Both ways are merged into one ladder.
    """
    own = (own_book.get("orderbook_fp") or {}).get("no_dollars") or []
    other = (opponent_book.get("orderbook_fp") or {}).get("yes_dollars") or []
    return _ladder(
        [Level(PRICE_SCALE - price_e4(price), _size_e2(size)) for price, size in [*own, *other]]
    )


def polymarket_buy_ladders(book_a: Json) -> tuple[list[Level], list[Level]]:
    """Prices at which each fighter can be bought on Polymarket, from token A's book.

    The two outcome tokens of a market share one book: an offer to sell A at p is the
    same resting order as a bid for B at 1 - p. So A is bought from A's asks, and B is
    bought against A's bids at one dollar minus the bid.
    """
    asks = [
        Level(price_e4(row["price"]), _size_e2(row["size"])) for row in book_a.get("asks") or []
    ]
    bids = [
        Level(PRICE_SCALE - price_e4(row["price"]), _size_e2(row["size"]))
        for row in book_a.get("bids") or []
    ]
    return _ladder(asks), _ladder(bids)
