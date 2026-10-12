"""Validate raw source records and normalise them into quotes.

Nothing is coerced silently: a record either becomes a `Quote` or is rejected with a
reason code. Freshness and cross-venue skew are not judged here; they depend on the
experiment and are applied when candidates are generated.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from fightprob.edge.domain import Level, QualityFlag, Quote, ReasonCode, jsonable, parse_utc

_CURRENCY = re.compile(r"[A-Z]{3}")
_REQUIRED = ("instrument", "venue", "observed_at", "currency")


@dataclass(frozen=True)
class Rejection:
    """Why a record was refused. `detail` names the field, never the payload."""

    index: int
    reason: ReasonCode
    detail: str


@dataclass(frozen=True)
class IngestResult:
    quotes: list[Quote]  # in replay order
    rejections: list[Rejection]
    sha256: str  # over the canonical serialisation of `quotes`

    @property
    def rejected_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rejection in self.rejections:
            counts[rejection.reason.value] = counts.get(rejection.reason.value, 0) + 1
        return dict(sorted(counts.items()))


class _Reject(Exception):
    def __init__(self, reason: ReasonCode, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _decimal(record: Mapping[str, Any], name: str, reason: ReasonCode) -> Decimal | None:
    raw = record.get(name)
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool) or not isinstance(raw, str | int | Decimal):
        raise _Reject(reason, f"{name} is not a decimal string")
    try:
        value = Decimal(raw)
    except InvalidOperation:
        raise _Reject(reason, f"{name} is malformed") from None
    if not value.is_finite():
        raise _Reject(reason, f"{name} is not finite")
    return value


def _levels(record: Mapping[str, Any], name: str) -> tuple[Level, ...]:
    """Depth beyond the top, held to the same rules as the top and required best-first."""
    raw = record.get(name) or []
    levels = []
    try:
        for price, size in raw:
            if any(
                isinstance(v, bool) or not isinstance(v, str | int | Decimal) for v in (price, size)
            ):
                raise TypeError
            levels.append(Level(Decimal(price), Decimal(size)))
    except (InvalidOperation, ValueError, TypeError):
        raise _Reject(ReasonCode.MALFORMED_RECORD, f"{name} is malformed") from None
    if any(not level.price.is_finite() or level.price <= 0 for level in levels):
        raise _Reject(ReasonCode.INVALID_PRICE, f"{name} has a non-positive or non-finite price")
    if any(not level.size.is_finite() or level.size < 0 for level in levels):
        raise _Reject(ReasonCode.INVALID_SIZE, f"{name} has a negative or non-finite size")
    prices = [level.price for level in levels]
    if prices != sorted(prices, reverse=name.startswith("bid")):
        raise _Reject(ReasonCode.MALFORMED_RECORD, f"{name} is not ordered best price first")
    return tuple(levels)


def _side(record: Mapping[str, Any], side: str) -> tuple[Decimal | None, Decimal | None]:
    price = _decimal(record, f"{side}_price", ReasonCode.INVALID_PRICE)
    size = _decimal(record, f"{side}_size", ReasonCode.INVALID_SIZE)
    if price is not None and price <= 0:
        raise _Reject(ReasonCode.INVALID_PRICE, f"{side}_price must be > 0")
    if size is not None and size < 0:
        raise _Reject(ReasonCode.INVALID_SIZE, f"{side}_size must be >= 0")
    return price, (size if price is not None else None)


def _identity(record: Mapping[str, Any]) -> str:
    """The source's own key when it has one, otherwise a hash of the record's content."""
    key = record.get("source_key")
    if isinstance(key, str) and key:
        return key
    content = json.dumps(jsonable(dict(record)), sort_keys=True, default=str)
    return "q-" + hashlib.sha256(content.encode()).hexdigest()[:20]


def normalise(
    records: Iterable[Mapping[str, Any]],
    dataset_id: str,
    *,
    instrument_map: Mapping[str, str] | None = None,
    venue_map: Mapping[str, str] | None = None,
) -> IngestResult:
    """Turn raw records into quotes, in replay order, with every refusal accounted for.

    `instrument_map` and `venue_map` translate a source's own names into canonical ids
    by exact lookup; a name they do not list is refused, never guessed. A repeated
    record is ignored, so ingesting the same data twice changes nothing.
    """
    quotes: list[Quote] = []
    rejections: list[Rejection] = []
    seen: set[str] = set()
    latest: dict[tuple[str, str], datetime] = {}
    for index, record in enumerate(records):
        try:
            missing = [name for name in _REQUIRED if not isinstance(record.get(name), str)]
            if missing:
                raise _Reject(ReasonCode.MALFORMED_RECORD, f"missing or non-text {missing[0]}")
            try:
                observed_at = parse_utc(record["observed_at"])
                source_raw = record.get("source_at")
                source_at = parse_utc(source_raw) if source_raw is not None else None
            except ValueError as error:
                raise _Reject(ReasonCode.INVALID_TIMESTAMP, str(error)) from None
            instrument, venue = record["instrument"], record["venue"]
            if instrument_map is not None:
                if instrument not in instrument_map:
                    raise _Reject(ReasonCode.INSTRUMENT_UNMAPPED, "instrument has no mapping")
                instrument = instrument_map[instrument]
            if venue_map is not None:
                if venue not in venue_map:
                    raise _Reject(ReasonCode.INSTRUMENT_UNMAPPED, "venue has no mapping")
                venue = venue_map[venue]
            if not _CURRENCY.fullmatch(record["currency"]):
                raise _Reject(ReasonCode.CURRENCY_MISMATCH, "currency is not an ISO code")
            bid_price, bid_size = _side(record, "bid")
            ask_price, ask_size = _side(record, "ask")
            if bid_price is None and ask_price is None:
                raise _Reject(ReasonCode.MISSING_EXECUTABLE_SIDE, "neither bid nor ask present")
            sequence_no = record.get("sequence_no")
            if sequence_no is not None and (
                isinstance(sequence_no, bool) or not isinstance(sequence_no, int)
            ):
                raise _Reject(ReasonCode.MALFORMED_RECORD, "sequence_no is not an integer")
            bid_levels, ask_levels = _levels(record, "bid_levels"), _levels(record, "ask_levels")
            quote_id = _identity(record)
            if quote_id in seen:
                raise _Reject(ReasonCode.DUPLICATE_RECORD, "repeated source record")
        except _Reject as refusal:
            rejections.append(Rejection(index, refusal.reason, refusal.detail))
            continue
        seen.add(quote_id)
        flags = []
        if bid_price is not None and ask_price is not None and bid_price > ask_price:
            flags.append(QualityFlag.CROSSED_BOOK)
        if bid_price is None or ask_price is None:
            flags.append(QualityFlag.MISSING_SIDE)
        previous = latest.get((instrument, venue))
        if previous is not None and observed_at < previous:
            flags.append(QualityFlag.OUT_OF_ORDER)
        latest[(instrument, venue)] = max(previous or observed_at, observed_at)
        quotes.append(
            Quote(
                quote_id=quote_id,
                dataset_id=dataset_id,
                instrument_id=instrument,
                venue_id=venue,
                observed_at=observed_at,
                source_at=source_at,
                bid_price=bid_price,
                bid_size=bid_size,
                ask_price=ask_price,
                ask_size=ask_size,
                currency=record["currency"],
                sequence_no=sequence_no,
                quality_flags=tuple(flags),
                bid_levels=bid_levels,
                ask_levels=ask_levels,
            )
        )
    quotes.sort(key=lambda quote: quote.sort_key)
    return IngestResult(quotes, rejections, checksum(quotes))


def checksum(quotes: Iterable[Quote]) -> str:
    """SHA-256 of the quotes' canonical serialisation, one JSON object per line."""
    digest = hashlib.sha256()
    for quote in quotes:
        digest.update(json.dumps(jsonable(quote), sort_keys=True).encode())
        digest.update(b"\n")
    return digest.hexdigest()
