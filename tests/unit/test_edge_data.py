from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest

from fightprob.edge.domain import (
    QualityFlag,
    ReasonCode,
)
from fightprob.edge.ingest import normalise

START = datetime(2026, 1, 5, 14, 30, tzinfo=UTC)
Json = dict[str, Any]


def _record(**changes: Any) -> Json:
    record: Json = {
        "source_key": "k1",
        "instrument": "ASSET",
        "venue": "V1",
        "observed_at": "2026-01-05T14:30:00+00:00",
        "bid_price": "99.95",
        "bid_size": "10",
        "ask_price": "100.05",
        "ask_size": "4",
        "currency": "USD",
        "sequence_no": 1,
    }
    record.update(changes)
    return {name: value for name, value in record.items() if value is not ...}


def test_a_valid_record_becomes_a_quote_with_exact_decimals_and_utc_time() -> None:
    eastern = _record(
        observed_at="2026-01-05T09:30:00-05:00", source_at="2026-01-05T09:29:59-05:00"
    )
    result = normalise([eastern], "d1", instrument_map={"ASSET": "CANON-1"})
    assert result.rejections == []
    quote = result.quotes[0]
    assert (quote.quote_id, quote.instrument_id, quote.dataset_id) == ("k1", "CANON-1", "d1")
    assert quote.observed_at == START and quote.observed_at.tzinfo is UTC
    assert (quote.bid_price, quote.ask_size) == (Decimal("99.95"), Decimal(4))
    assert quote.quality_flags == ()


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"observed_at": "2026-01-05T14:30:00"}, ReasonCode.INVALID_TIMESTAMP),  # no timezone
        ({"observed_at": "yesterday"}, ReasonCode.INVALID_TIMESTAMP),
        ({"bid_price": "abc"}, ReasonCode.INVALID_PRICE),
        ({"ask_price": "0"}, ReasonCode.INVALID_PRICE),
        ({"ask_price": 100.05}, ReasonCode.INVALID_PRICE),  # binary floats are not accepted
        ({"bid_size": "-1"}, ReasonCode.INVALID_SIZE),
        ({"bid_price": None, "ask_price": None}, ReasonCode.MISSING_EXECUTABLE_SIDE),
        ({"currency": "dollars"}, ReasonCode.CURRENCY_MISMATCH),
        ({"instrument": "UNKNOWN"}, ReasonCode.INSTRUMENT_UNMAPPED),
        ({"venue": ...}, ReasonCode.MALFORMED_RECORD),
        ({"sequence_no": "7"}, ReasonCode.MALFORMED_RECORD),
    ],
)
def test_invalid_records_are_rejected_with_a_reason_code(changes: Json, reason: ReasonCode) -> None:
    result = normalise([_record(**changes)], "d1", instrument_map={"ASSET": "CANON-1"})
    assert result.quotes == []
    assert [rejection.reason for rejection in result.rejections] == [reason]
    assert result.rejected_counts == {reason.value: 1}
    assert "99.95" not in result.rejections[0].detail  # the payload is not echoed


def test_flags_duplicates_and_order_are_handled_without_losing_records() -> None:
    records = [
        _record(source_key="a", observed_at="2026-01-05T14:30:02+00:00"),
        _record(source_key="b", observed_at="2026-01-05T14:30:01+00:00"),  # arrives late
        _record(source_key="c", bid_price="101", sequence_no=3),  # bid above ask
        _record(source_key="d", ask_price=None, ask_size=None, sequence_no=4),
        _record(source_key="a", observed_at="2026-01-05T14:30:02+00:00"),  # repeated
    ]
    result = normalise(records, "d1")
    assert [r.reason for r in result.rejections] == [ReasonCode.DUPLICATE_RECORD]
    flags = {quote.quote_id: quote.quality_flags for quote in result.quotes}
    assert flags["a"] == ()
    assert QualityFlag.OUT_OF_ORDER in flags["b"]
    assert QualityFlag.CROSSED_BOOK in flags["c"]  # kept and flagged, not dropped
    assert QualityFlag.MISSING_SIDE in flags["d"]
    assert [q.quote_id for q in result.quotes] == ["c", "d", "b", "a"]  # replay order
    again = normalise(records + records, "d1")
    assert again.quotes == result.quotes and again.sha256 == result.sha256  # idempotent
