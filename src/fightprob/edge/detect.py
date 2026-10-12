"""Find and explain cross-venue discrepancies: buy at one venue's ask, sell at another's bid.

Every evaluation returns an observation that says what was compared, what it would
cost, and why it was or was not a candidate. A candidate is a theoretical discrepancy
under one configuration, not an order.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from fightprob.edge.domain import (
    CandidateObservation,
    Decision,
    ExperimentConfig,
    QualityFlag,
    Quote,
    ReasonCode,
    Side,
)


def quality_failures(
    buy: Quote, sell: Quote, now: datetime, config: ExperimentConfig
) -> tuple[ReasonCode, ...]:
    """Every reason the pair may not be compared at `now`; empty when it is eligible."""
    reasons = []
    if buy.currency != sell.currency:
        reasons.append(ReasonCode.CURRENCY_MISMATCH)
    max_age = timedelta(milliseconds=config.max_quote_age_ms)
    if now - buy.observed_at > max_age or now - sell.observed_at > max_age:
        reasons.append(ReasonCode.STALE_QUOTE)
    skew = abs(buy.observed_at - sell.observed_at)
    if skew > timedelta(milliseconds=config.max_cross_venue_skew_ms):
        reasons.append(ReasonCode.TIME_SKEW_TOO_LARGE)
    if not (buy.ask_price is not None and buy.ask_size) or not (
        sell.bid_price is not None and sell.bid_size
    ):
        reasons.append(ReasonCode.MISSING_EXECUTABLE_SIDE)  # absent, or nothing displayed
    crossed = QualityFlag.CROSSED_BOOK
    if not config.allow_crossed and (crossed in buy.quality_flags or crossed in sell.quality_flags):
        reasons.append(ReasonCode.CROSSED_BOOK)
    return tuple(reasons)


def evaluate_pair(
    buy: Quote, sell: Quote, now: datetime, config: ExperimentConfig
) -> CandidateObservation:
    """Evaluate buying at `buy`'s ask and selling at `sell`'s bid, as of `now`."""
    reasons = quality_failures(buy, sell, now, config)
    quantity = gross = buy_fee = sell_fee = buy_slip = sell_slip = net = edge = None
    if reasons:
        decision = Decision.REJECTED_DATA_QUALITY
    else:
        ask, bid = buy.ask_price, sell.bid_price
        assert ask is not None and bid is not None and buy.ask_size and sell.bid_size
        quantity = min(buy.ask_size, sell.bid_size, config.max_quantity)
        gross = quantity * (bid - ask)
        buy_fee = config.fee(buy.venue_id, Side.BUY, ask, quantity)
        sell_fee = config.fee(sell.venue_id, Side.SELL, bid, quantity)
        buy_slip, sell_slip = config.slippage(ask, quantity), config.slippage(bid, quantity)
        net = gross - buy_fee - sell_fee - buy_slip - sell_slip
        edge = net / quantity
        if gross <= 0:
            decision = Decision.NO_POSITIVE_GROSS_SPREAD
        elif edge < config.min_net_edge:
            decision = Decision.COST_ERASED_EDGE
        else:
            decision = Decision.COST_ADJUSTED_CANDIDATE
    return CandidateObservation(
        observation_id=f"{buy.quote_id}>{sell.quote_id}@{now.isoformat()}",
        event_time=now,
        instrument_id=buy.instrument_id,
        buy_venue_id=buy.venue_id,
        sell_venue_id=sell.venue_id,
        buy_quote_id=buy.quote_id,
        sell_quote_id=sell.quote_id,
        buy_observed_at=buy.observed_at,
        sell_observed_at=sell.observed_at,
        buy_ask=buy.ask_price,
        buy_ask_size=buy.ask_size,
        sell_bid=sell.bid_price,
        sell_bid_size=sell.bid_size,
        quantity=quantity,
        gross_pnl=gross,
        buy_fee=buy_fee,
        sell_fee=sell_fee,
        buy_slippage=buy_slip,
        sell_slippage=sell_slip,
        net_pnl=net,
        net_edge_per_unit=edge,
        decision=decision,
        reason_codes=reasons,
    )


class Detector:
    """Keeps each venue's latest quote per instrument and evaluates pairs as quotes arrive.

    Quotes must be fed in replay order. A new quote is compared with every other venue's
    latest quote for the same instrument, in both directions.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.latest: dict[str, dict[str, Quote]] = {}

    def on_quote(self, quote: Quote) -> list[CandidateObservation]:
        book = self.latest.setdefault(quote.instrument_id, {})
        book[quote.venue_id] = quote
        observations = []
        for venue in sorted(book):
            if venue == quote.venue_id:
                continue
            other = book[venue]
            observations.append(evaluate_pair(quote, other, quote.observed_at, self.config))
            observations.append(evaluate_pair(other, quote, quote.observed_at, self.config))
        return observations


def detect(quotes: Iterable[Quote], config: ExperimentConfig) -> Iterator[CandidateObservation]:
    """Every pair evaluation over a dataset, in replay order."""
    detector = Detector(config)
    for quote in sorted(quotes, key=lambda q: q.sort_key):
        yield from detector.on_quote(quote)


@dataclass(frozen=True)
class Episode:
    """Consecutive candidate observations of one instrument, direction and venue pair."""

    instrument_id: str
    buy_venue_id: str
    sell_venue_id: str
    start: datetime
    end: datetime  # when the pair stopped qualifying, or its last sighting if it never did
    observations: int
    peak_net_edge: Decimal

    @property
    def duration_ms(self) -> float:
        return (self.end - self.start) / timedelta(milliseconds=1)


class EpisodeTracker:
    """Groups candidate observations into episodes as evaluations arrive.

    It must be fed every evaluation, not only the candidates: an episode ends when its
    pair is evaluated and no longer qualifies, or when the candidate is not seen again
    within `gap_ms`.
    """

    def __init__(self, gap_ms: int) -> None:
        self.gap = timedelta(milliseconds=gap_ms)
        self.open: dict[tuple[str, str, str], Episode] = {}
        self.done: list[Episode] = []

    def add(self, observation: CandidateObservation) -> None:
        key = observation.key
        current = self.open.get(key)
        is_candidate = observation.decision is Decision.COST_ADJUSTED_CANDIDATE
        if current is not None and (
            not is_candidate or observation.event_time - current.end > self.gap
        ):
            ended = (
                current.end if is_candidate else min(observation.event_time, current.end + self.gap)
            )
            self.done.append(dataclasses.replace(current, end=ended))
            current = None
            del self.open[key]
        if is_candidate:
            assert observation.net_edge_per_unit is not None
            if current is None:
                self.open[key] = Episode(
                    *key, observation.event_time, observation.event_time, 1,
                    observation.net_edge_per_unit,
                )  # fmt: skip
            else:
                self.open[key] = Episode(
                    *key, current.start, observation.event_time, current.observations + 1,
                    max(current.peak_net_edge, observation.net_edge_per_unit),
                )  # fmt: skip

    def episodes(self) -> list[Episode]:
        """Finished and still-open episodes, in order of start."""
        return sorted(
            [*self.done, *self.open.values()],
            key=lambda e: (e.start, e.instrument_id, e.buy_venue_id, e.sell_venue_id),
        )


def group_episodes(observations: Iterable[CandidateObservation], gap_ms: int) -> list[Episode]:
    """Group a complete stream of evaluations into episodes; the observations are kept."""
    tracker = EpisodeTracker(gap_ms)
    for observation in observations:
        tracker.add(observation)
    return tracker.episodes()
