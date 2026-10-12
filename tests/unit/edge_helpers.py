"""Shared builders for the cross-venue engine tests."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from fightprob.edge.domain import ExperimentConfig, Level, QualityFlag, Quote

T0 = datetime(2026, 1, 5, 14, 30, tzinfo=UTC)
FREE = ExperimentConfig(
    buy_fee_bps=Decimal(0), sell_fee_bps=Decimal(0), slippage_bps_per_leg=Decimal(0)
)


def D(value: str | int | None) -> Decimal | None:  # noqa: N802 - reads as a literal
    return None if value is None else Decimal(str(value))


def at(ms: int) -> datetime:
    return T0 + timedelta(milliseconds=ms)


def quote(
    venue: str,
    ms: int,
    bid: str | None,
    ask: str | None,
    bid_size: str | int | None = 10,
    ask_size: str | int | None = 10,
    *,
    instrument: str = "X",
    currency: str = "USD",
    flags: Sequence[QualityFlag] = (),
    bid_levels: Sequence[tuple[str, str]] = (),
    ask_levels: Sequence[tuple[str, str]] = (),
    quote_id: str | None = None,
) -> Quote:
    return Quote(
        quote_id=quote_id or f"{venue}-{instrument}-{ms}",
        dataset_id="test",
        instrument_id=instrument,
        venue_id=venue,
        observed_at=at(ms),
        source_at=None,
        bid_price=D(bid),
        bid_size=D(bid_size) if bid is not None else None,
        ask_price=D(ask),
        ask_size=D(ask_size) if ask is not None else None,
        currency=currency,
        sequence_no=ms,
        quality_flags=tuple(flags),
        bid_levels=tuple(Level(Decimal(p), Decimal(s)) for p, s in bid_levels),
        ask_levels=tuple(Level(Decimal(p), Decimal(s)) for p, s in ask_levels),
    )
