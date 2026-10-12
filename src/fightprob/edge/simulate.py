"""Event-time replay: detect candidates, send simulated two-leg orders, keep a ledger.

Quotes are replayed in the order (event time, sequence number, id). A candidate seen at
time t becomes a two-leg order that arrives at t + latency and fills against whatever
each venue displays then: every quote up to and including the arrival time has been
applied and none after it, so a decision can never use data from its future. The two
legs fill independently; a shortfall on one leaves a residual position, which is carried
at the average of the venues' latest fresh mids.

Simulation only. An order here is a record in a list; nothing is sent anywhere.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal

from fightprob.edge.detect import Detector, Episode, EpisodeTracker
from fightprob.edge.domain import (
    CandidateObservation,
    Decision,
    ExperimentConfig,
    Fill,
    FillPolicy,
    Level,
    OrderStatus,
    QualityFlag,
    Quote,
    Side,
)

ZERO = Decimal(0)


@dataclass(frozen=True)
class Order:
    order_id: str
    observation_id: str
    instrument_id: str
    buy_venue_id: str
    sell_venue_id: str
    decided_at: datetime
    arrives_at: datetime
    quantity: Decimal
    buy_limit: Decimal  # highest price the buy leg accepts
    sell_limit: Decimal  # lowest price the sell leg accepts


@dataclass(frozen=True)
class OrderResult:
    order: Order
    status: OrderStatus
    bought: Decimal
    sold: Decimal
    notes: tuple[str, ...]  # why a leg fell short of the requested quantity


@dataclass(frozen=True)
class LedgerEvent:
    time: datetime
    kind: str
    detail: str


@dataclass
class SimulationResult:
    observations: list[CandidateObservation] = field(default_factory=list)  # the notable ones
    episodes: list[Episode] = field(default_factory=list)  # grouped over every evaluation
    decision_counts: dict[str, int] = field(default_factory=dict)
    reason_counts: dict[str, int] = field(default_factory=dict)
    orders: list[OrderResult] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    events: list[LedgerEvent] = field(default_factory=list)
    equity: list[tuple[datetime, Decimal]] = field(default_factory=list)
    currency: str | None = None
    cash: Decimal = ZERO
    fees: Decimal = ZERO
    slippage: Decimal = ZERO
    positions: dict[tuple[str, str], Decimal] = field(default_factory=dict)  # (venue, instrument)
    marks: dict[str, Decimal] = field(default_factory=dict)
    exposure_ms: float = 0.0  # time spent with a residual position, summed over instruments
    max_residual: Decimal = ZERO
    quotes_replayed: int = 0

    def net_position(self, instrument_id: str) -> Decimal:
        return sum(
            (
                size
                for (_, instrument), size in self.positions.items()
                if instrument == instrument_id
            ),
            ZERO,
        )

    @property
    def residual_value(self) -> Decimal:
        """Residual positions at their marks. Matched buys and sells net to nothing."""
        instruments = {instrument for _, instrument in self.positions}
        return sum(
            (self.net_position(name) * self.marks.get(name, ZERO) for name in instruments), ZERO
        )

    @property
    def net_pnl(self) -> Decimal:
        return self.cash + self.residual_value


def notable(observation: CandidateObservation) -> bool:
    """Worth keeping row by row: anything with a positive raw spread, whatever became of it."""
    if observation.decision is Decision.NO_POSITIVE_GROSS_SPREAD:
        return False
    if observation.buy_ask is None or observation.sell_bid is None:
        return False
    return observation.sell_bid > observation.buy_ask


class LedgerError(RuntimeError):
    """The simulated books would no longer reconcile; the run stops instead of guessing."""


class _Replay:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.detector = Detector(config)
        self.episodes = EpisodeTracker(config.episode_gap_ms)
        self.result = SimulationResult()
        self.pending: deque[Order] = deque()
        self.in_flight: set[tuple[str, str, str]] = set()
        self.blocked: set[tuple[str, str, str]] = set()
        self.taken: dict[tuple[str, Side], Decimal] = {}  # displayed size already consumed
        self.exposed_since: dict[str, datetime] = {}
        self.mids: dict[str, dict[str, tuple[datetime, Decimal]]] = {}
        self.orders_sent = 0
        self.max_age = timedelta(milliseconds=config.max_quote_age_ms)

    # Displayed liquidity -------------------------------------------------------------

    def _levels(self, quote: Quote, side: Side, limit: Decimal) -> list[Level]:
        """What one side of a quote still offers within `limit`, best price first."""
        if side is Side.BUY:
            top, size, depth = quote.ask_price, quote.ask_size, quote.ask_levels
        else:
            top, size, depth = quote.bid_price, quote.bid_size, quote.bid_levels
        if top is None or size is None:
            return []
        levels = [Level(top, size)]
        if self.config.fill_policy is FillPolicy.DEPTH_AWARE and depth:
            levels = list(depth)
        used = self.taken.get((quote.quote_id, side), ZERO)
        remaining = []
        for level in levels:
            skipped = min(used, level.size)
            used -= skipped
            within = level.price <= limit if side is Side.BUY else level.price >= limit
            if within and level.size > skipped:
                remaining.append(Level(level.price, level.size - skipped))
        return remaining

    def _depth(self, quote: Quote, side: Side, limit: Decimal) -> Decimal:
        return sum((level.size for level in self._levels(quote, side, limit)), ZERO)

    def _usable(self, quote: Quote | None, now: datetime) -> bool:
        if quote is None or now - quote.observed_at > self.max_age:
            return False
        return self.config.allow_crossed or QualityFlag.CROSSED_BOOK not in quote.quality_flags

    def _room(self, venue: str, instrument: str, side: Side) -> Decimal:
        """How much more can be bought or sold on a venue within the position limit."""
        position = self.result.positions.get((venue, instrument), ZERO)
        signed = position if side is Side.BUY else -position
        return self.config.max_inventory_abs - signed

    # Decisions -----------------------------------------------------------------------

    def consider(self, observation: CandidateObservation) -> None:
        """Turn a candidate into an order, unless one is in flight or nothing can be done."""
        key = observation.key
        if observation.decision is not Decision.COST_ADJUSTED_CANDIDATE or key in self.in_flight:
            return
        instrument, buy_venue, sell_venue = key
        book = self.detector.latest[instrument]
        assert observation.buy_ask is not None and observation.sell_bid is not None
        assert observation.net_edge_per_unit is not None
        # Each leg may give up half of the edge above the threshold before it stops filling.
        cushion = (observation.net_edge_per_unit - self.config.min_net_edge) / 2
        buy_limit, sell_limit = observation.buy_ask + cushion, observation.sell_bid - cushion
        offered = self._depth(book[buy_venue], Side.BUY, buy_limit)
        wanted = self._depth(book[sell_venue], Side.SELL, sell_limit)
        room = min(
            self._room(buy_venue, instrument, Side.BUY),
            self._room(sell_venue, instrument, Side.SELL),
        )
        quantity = min(offered, wanted, self.config.max_quantity, room)
        if 0 < quantity != observation.quantity:
            # The edge was worked out for another quantity, and a fee rounded up to a
            # quantum does not shrink with the order. Check it again at this size.
            ask, bid = observation.buy_ask, observation.sell_bid
            net = (
                quantity * (bid - ask)
                - self.config.fee(buy_venue, Side.BUY, ask, quantity)
                - self.config.fee(sell_venue, Side.SELL, bid, quantity)
                - self.config.slippage(ask, quantity)
                - self.config.slippage(bid, quantity)
            )
            if net / quantity < self.config.min_net_edge:
                return
        if quantity <= 0:
            if room <= 0 and key not in self.blocked:
                self.blocked.add(key)
                self.result.events.append(
                    LedgerEvent(
                        observation.event_time,
                        "INVENTORY_LIMIT",
                        f"{instrument}: no order sent, position limit "
                        f"{self.config.max_inventory_abs} reached on {buy_venue} or {sell_venue}",
                    )
                )
            return
        self.blocked.discard(key)
        self.in_flight.add(key)
        self.orders_sent += 1
        self.pending.append(
            Order(
                order_id=f"o{self.orders_sent:06d}",
                observation_id=observation.observation_id,
                instrument_id=instrument,
                buy_venue_id=buy_venue,
                sell_venue_id=sell_venue,
                decided_at=observation.event_time,
                arrives_at=observation.event_time + timedelta(milliseconds=self.config.latency_ms),
                quantity=quantity,
                buy_limit=buy_limit,
                sell_limit=sell_limit,
            )
        )

    # Execution -----------------------------------------------------------------------

    def _fill_leg(self, order: Order, side: Side) -> tuple[Decimal, str | None]:
        venue = order.buy_venue_id if side is Side.BUY else order.sell_venue_id
        limit = order.buy_limit if side is Side.BUY else order.sell_limit
        quote = self.detector.latest[order.instrument_id].get(venue)
        if quote is None or not self._usable(quote, order.arrives_at):
            return ZERO, f"{side.value} leg: no fresh, valid quote on {venue} at arrival"
        if self.result.currency not in (None, quote.currency):
            raise LedgerError(f"fill in {quote.currency} on a {self.result.currency} ledger")
        need = min(order.quantity, self._room(venue, order.instrument_id, side))
        if need < order.quantity:
            self.result.events.append(
                LedgerEvent(
                    order.arrives_at,
                    "INVENTORY_LIMIT",
                    f"{order.order_id}: {side.value} leg cut to {max(need, ZERO)} by the position "
                    f"limit on {venue}",
                )
            )
        filled = ZERO
        for level in self._levels(quote, side, limit):
            if need <= 0:
                break
            quantity = min(need, level.size)
            fee = self.config.fee(venue, side, level.price, quantity)
            slippage = self.config.slippage(level.price, quantity)
            self.result.fills.append(
                Fill(
                    fill_id=f"f{len(self.result.fills) + 1:06d}",
                    order_id=order.order_id,
                    observation_id=order.observation_id,
                    venue_id=venue,
                    instrument_id=order.instrument_id,
                    side=side,
                    price=level.price,
                    quantity=quantity,
                    simulated_at=order.arrives_at,
                    fee=fee,
                    slippage=slippage,
                    fill_reason=self.config.fill_policy.value,
                )
            )
            signed = quantity if side is Side.BUY else -quantity
            self.result.currency = quote.currency
            self.result.cash -= signed * level.price + fee + slippage
            self.result.fees += fee
            self.result.slippage += slippage
            key = (venue, order.instrument_id)
            self.result.positions[key] = self.result.positions.get(key, ZERO) + signed
            self.taken[(quote.quote_id, side)] = (
                self.taken.get((quote.quote_id, side), ZERO) + quantity
            )
            self.result.marks.setdefault(order.instrument_id, level.price)
            need -= quantity
            filled += quantity
        if filled == order.quantity:
            return filled, None
        return filled, (
            f"{side.value} leg: {filled} of {order.quantity} filled on {venue} within limit {limit}"
        )

    def execute(self, order: Order) -> None:
        bought, buy_note = self._fill_leg(order, Side.BUY)
        sold, sell_note = self._fill_leg(order, Side.SELL)
        if bought == sold == order.quantity:
            status = OrderStatus.FILLED
        elif bought == sold == 0:
            status = OrderStatus.SIMULATOR_NOT_FILLED
        else:
            status = OrderStatus.PARTIAL_FILL
        notes = tuple(note for note in (buy_note, sell_note) if note)
        self.result.orders.append(OrderResult(order, status, bought, sold, notes))
        self.in_flight.discard((order.instrument_id, order.buy_venue_id, order.sell_venue_id))
        self._mark(order.arrives_at, order.instrument_id)

    def _mark(self, now: datetime, instrument: str) -> None:
        """Record equity and track how long a residual position has been open."""
        net = self.result.net_position(instrument)
        self.result.max_residual = max(self.result.max_residual, abs(net))
        if net != 0:
            self.exposed_since.setdefault(instrument, now)
        elif instrument in self.exposed_since:
            self.result.exposure_ms += (now - self.exposed_since.pop(instrument)) / timedelta(
                milliseconds=1
            )
        equity = self.result.net_pnl
        if not self.result.equity or self.result.equity[-1][1] != equity:
            self.result.equity.append((now, equity))

    # Replay --------------------------------------------------------------------------

    def run(self, quotes: Iterable[Quote], keep: Callable[[CandidateObservation], bool]) -> None:
        seen: set[str] = set()
        last: datetime | None = None
        for quote in sorted(quotes, key=lambda q: q.sort_key):
            if quote.quote_id in seen:
                continue  # a repeated event must not create a second fill
            seen.add(quote.quote_id)
            now = last = quote.observed_at
            while self.pending and self.pending[0].arrives_at < now:
                self.execute(self.pending.popleft())
            self.result.quotes_replayed += 1
            for observation in self.detector.on_quote(quote):
                counts = self.result.decision_counts
                counts[observation.decision.value] = counts.get(observation.decision.value, 0) + 1
                for reason in observation.reason_codes:
                    reasons = self.result.reason_counts
                    reasons[reason.value] = reasons.get(reason.value, 0) + 1
                self.episodes.add(observation)
                if keep(observation):
                    self.result.observations.append(observation)
                self.consider(observation)
            mid = quote.mid
            if mid is not None and QualityFlag.CROSSED_BOOK not in quote.quality_flags:
                # Marking at one venue's mid would swing with every quote while the venues
                # disagree, which is exactly when positions exist; the average does not.
                mids = self.mids.setdefault(quote.instrument_id, {})
                mids[quote.venue_id] = (now, mid)
                fresh = [value for seen_at, value in mids.values() if now - seen_at <= self.max_age]
                self.result.marks[quote.instrument_id] = sum(fresh, ZERO) / len(fresh)
                if self.result.positions:
                    self._mark(now, quote.instrument_id)
        while self.pending:
            last = max(last or self.pending[0].arrives_at, self.pending[0].arrives_at)
            self.execute(self.pending.popleft())
        for since in self.exposed_since.values():
            assert last is not None
            self.result.exposure_ms += (last - since) / timedelta(milliseconds=1)
        self.result.episodes = self.episodes.episodes()


def simulate(
    quotes: Iterable[Quote],
    config: ExperimentConfig,
    *,
    keep: Callable[[CandidateObservation], bool] = notable,
) -> SimulationResult:
    """Replay a dataset under one configuration. Deterministic for fixed inputs."""
    replay = _Replay(config)
    replay.run(quotes, keep)
    for counts in (replay.result.decision_counts, replay.result.reason_counts):
        ordered = dict(sorted(counts.items()))
        counts.clear()
        counts.update(ordered)
    return replay.result
