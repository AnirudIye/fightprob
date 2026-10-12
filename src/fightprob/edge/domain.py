"""Contracts of the cross-venue research engine: quotes, configuration and results.

Prices, sizes and money are `Decimal`; timestamps are timezone-aware UTC. Everything
here is plain data with validation, free of storage and web concerns.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from enum import StrEnum
from typing import Any

SIMULATION_LABEL = "SIMULATION ONLY - modelled results; no orders were placed and nothing is profit"
BPS = Decimal(10_000)


class SourceType(StrEnum):
    SYNTHETIC = "SYNTHETIC"
    HISTORICAL_FILE = "HISTORICAL_FILE"
    APPROVED_ADAPTER = "APPROVED_ADAPTER"


class QualityFlag(StrEnum):
    STALE = "STALE"
    CROSSED_BOOK = "CROSSED_BOOK"
    MISSING_SIDE = "MISSING_SIDE"
    OUT_OF_ORDER = "OUT_OF_ORDER"


class ReasonCode(StrEnum):
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    INVALID_PRICE = "INVALID_PRICE"
    INVALID_SIZE = "INVALID_SIZE"
    CROSSED_BOOK = "CROSSED_BOOK"
    STALE_QUOTE = "STALE_QUOTE"
    TIME_SKEW_TOO_LARGE = "TIME_SKEW_TOO_LARGE"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    INSTRUMENT_UNMAPPED = "INSTRUMENT_UNMAPPED"
    DUPLICATE_RECORD = "DUPLICATE_RECORD"
    MISSING_EXECUTABLE_SIDE = "MISSING_EXECUTABLE_SIDE"
    MALFORMED_RECORD = "MALFORMED_RECORD"  # a required field is absent or of the wrong type


class Decision(StrEnum):
    REJECTED_DATA_QUALITY = "REJECTED_DATA_QUALITY"
    NO_POSITIVE_GROSS_SPREAD = "NO_POSITIVE_GROSS_SPREAD"
    COST_ERASED_EDGE = "COST_ERASED_EDGE"
    COST_ADJUSTED_CANDIDATE = "COST_ADJUSTED_CANDIDATE"


class OrderStatus(StrEnum):
    FILLED = "FILLED"
    PARTIAL_FILL = "PARTIAL_FILL"
    SIMULATOR_NOT_FILLED = "SIMULATOR_NOT_FILLED"


class FillPolicy(StrEnum):
    DISPLAYED_TOP_OF_BOOK = "DISPLAYED_TOP_OF_BOOK"
    DEPTH_AWARE = "DEPTH_AWARE"


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class FeeKind(StrEnum):
    BPS = "BPS"  # notional x rate / 10,000
    QUADRATIC = "QUADRATIC"  # rate x quantity x price x (1 - price), for contracts priced 0 to 1


@dataclass(frozen=True)
class FeeSchedule:
    """A venue's modelled fee. `quantum` rounds the fee up to a multiple of itself."""

    kind: FeeKind
    rate: Decimal
    quantum: Decimal = Decimal(0)

    def fee(self, price: Decimal, quantity: Decimal) -> Decimal:
        if self.kind is FeeKind.BPS:
            raw = price * quantity * self.rate / BPS
        else:
            raw = self.rate * quantity * price * (1 - price)
        if self.quantum > 0:
            return (raw / self.quantum).to_integral_value(rounding=ROUND_CEILING) * self.quantum
        return raw


@dataclass(frozen=True)
class Level:
    price: Decimal
    size: Decimal


@dataclass(frozen=True)
class Quote:
    """One venue's normalised quote for one instrument at one moment.

    A missing size means unknown, never unlimited. `bid_levels` and `ask_levels` hold
    the book beyond the top when the source supplies it, best price first.
    """

    quote_id: str
    dataset_id: str
    instrument_id: str
    venue_id: str
    observed_at: datetime
    source_at: datetime | None
    bid_price: Decimal | None
    bid_size: Decimal | None
    ask_price: Decimal | None
    ask_size: Decimal | None
    currency: str
    sequence_no: int | None
    quality_flags: tuple[QualityFlag, ...] = ()
    bid_levels: tuple[Level, ...] = ()
    ask_levels: tuple[Level, ...] = ()

    @property
    def sort_key(self) -> tuple[datetime, int, str]:
        """Replay order: event time, then source sequence, then id."""
        return (
            self.observed_at,
            -1 if self.sequence_no is None else self.sequence_no,
            self.quote_id,
        )

    @property
    def mid(self) -> Decimal | None:
        if self.bid_price is None or self.ask_price is None:
            return None
        return (self.bid_price + self.ask_price) / 2


class ConfigError(ValueError):
    """An experiment configuration failed validation. `errors` maps field to message."""

    code = "INVALID_CONFIG"

    def __init__(self, errors: dict[str, str]) -> None:
        super().__init__("; ".join(f"{name}: {message}" for name, message in errors.items()))
        self.errors = errors


MAX_MS = 86_400_000  # one day; longer delays and windows are refused as mistakes
_INT_FIELDS = ("max_quote_age_ms", "max_cross_venue_skew_ms", "latency_ms", "episode_gap_ms")
_DECIMAL_FIELDS = (
    "max_quantity", "buy_fee_bps", "sell_fee_bps", "slippage_bps_per_leg", "min_net_edge",
    "max_inventory_abs",
)  # fmt: skip


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything a run depends on besides the dataset. Stored with the run, unchanged.

    `venue_fees` replaces the basis-point fee for the venues it names; other venues pay
    `buy_fee_bps` and `sell_fee_bps` of notional.
    """

    max_quote_age_ms: int = 2000
    max_cross_venue_skew_ms: int = 500
    max_quantity: Decimal = Decimal(10)
    buy_fee_bps: Decimal = Decimal(2)
    sell_fee_bps: Decimal = Decimal(2)
    slippage_bps_per_leg: Decimal = Decimal(1)
    latency_ms: int = 100
    min_net_edge: Decimal = Decimal("0.01")
    fill_policy: FillPolicy = FillPolicy.DISPLAYED_TOP_OF_BOOK
    random_seed: int = 42
    max_inventory_abs: Decimal = Decimal(100)
    episode_gap_ms: int = 1000
    allow_crossed: bool = False
    venue_fees: Mapping[str, FeeSchedule] = field(default_factory=dict)

    def __post_init__(self) -> None:
        errors: dict[str, str] = {}
        for name in (*_INT_FIELDS, "random_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                errors[name] = "must be an integer"
            elif name != "random_seed" and not 0 <= value <= MAX_MS:
                errors[name] = f"must be between 0 and {MAX_MS}"
        for name in _DECIMAL_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite():
                errors[name] = "must be a finite decimal"
            elif name in ("max_quantity", "max_inventory_abs") and value <= 0:
                errors[name] = "must be > 0"
            elif name != "min_net_edge" and value < 0:
                errors[name] = "must be >= 0"
        if not isinstance(self.fill_policy, FillPolicy):
            errors["fill_policy"] = f"must be one of {[policy.value for policy in FillPolicy]}"
        if not isinstance(self.allow_crossed, bool):
            errors["allow_crossed"] = "must be true or false"
        for venue, schedule in self.venue_fees.items():
            finite = schedule.rate.is_finite() and schedule.quantum.is_finite()
            if not finite or schedule.rate < 0 or schedule.quantum < 0:
                errors[f"venue_fees.{venue}"] = "rate and quantum must be finite and >= 0"
        if errors:
            raise ConfigError(errors)

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> ExperimentConfig:
        """Build from request-style data: decimals as strings or numbers, enums by name."""
        known = {f.name for f in dataclasses.fields(cls)}
        errors = {name: "unknown parameter" for name in payload if name not in known}
        values: dict[str, Any] = {}
        for name, raw in payload.items():
            if name in errors:
                continue
            try:
                if name in _DECIMAL_FIELDS:
                    if isinstance(raw, bool) or not isinstance(raw, str | int | float | Decimal):
                        raise InvalidOperation
                    values[name] = Decimal(str(raw))
                elif name == "fill_policy":
                    values[name] = FillPolicy(raw)
                elif name == "venue_fees":
                    values[name] = {
                        venue: FeeSchedule(
                            FeeKind(spec["kind"]),
                            Decimal(str(spec["rate"])),
                            Decimal(str(spec.get("quantum", "0"))),
                        )
                        for venue, spec in raw.items()
                    }
                else:
                    values[name] = raw
            except (InvalidOperation, ValueError, KeyError, TypeError, AttributeError):
                errors[name] = "malformed value"
        try:
            config = cls(**values)
        except ConfigError as invalid:  # report these together with the malformed ones
            raise ConfigError(invalid.errors | errors) from None
        if errors:
            raise ConfigError(errors)
        return config

    def to_json(self) -> dict[str, Any]:
        result: dict[str, Any] = jsonable(self)
        return result

    def fee(self, venue_id: str, side: Side, price: Decimal, quantity: Decimal) -> Decimal:
        schedule = self.venue_fees.get(venue_id)
        if schedule is not None:
            return schedule.fee(price, quantity)
        bps = self.buy_fee_bps if side is Side.BUY else self.sell_fee_bps
        return price * quantity * bps / BPS

    def slippage(self, price: Decimal, quantity: Decimal) -> Decimal:
        return price * quantity * self.slippage_bps_per_leg / BPS


@dataclass(frozen=True)
class CandidateObservation:
    """One evaluation of buying on one venue and selling on another, with its reasons.

    Carries every input of the calculation, so the decision can be checked by hand
    without rerunning the detector. Money fields are None when data quality stopped the
    calculation before it.
    """

    observation_id: str
    event_time: datetime
    instrument_id: str
    buy_venue_id: str
    sell_venue_id: str
    buy_quote_id: str
    sell_quote_id: str
    buy_observed_at: datetime
    sell_observed_at: datetime
    buy_ask: Decimal | None
    buy_ask_size: Decimal | None
    sell_bid: Decimal | None
    sell_bid_size: Decimal | None
    quantity: Decimal | None
    gross_pnl: Decimal | None
    buy_fee: Decimal | None
    sell_fee: Decimal | None
    buy_slippage: Decimal | None
    sell_slippage: Decimal | None
    net_pnl: Decimal | None
    net_edge_per_unit: Decimal | None
    decision: Decision
    reason_codes: tuple[ReasonCode, ...] = ()

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.instrument_id, self.buy_venue_id, self.sell_venue_id)


@dataclass(frozen=True)
class Fill:
    fill_id: str
    order_id: str
    observation_id: str
    venue_id: str
    instrument_id: str
    side: Side
    price: Decimal
    quantity: Decimal
    simulated_at: datetime
    fee: Decimal
    slippage: Decimal
    fill_reason: str


def parse_utc(value: object) -> datetime:
    """Parse an ISO-8601 timestamp that states its offset; naive values are refused."""
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("timestamp has no timezone")
    return parsed.astimezone(UTC)


def jsonable(value: Any) -> Any:
    """Plain JSON data: decimals as strings, times as ISO-8601, enums by value."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(item) for item in value]
    return value
