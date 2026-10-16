"""Real venues as a data source: Kalshi and Polymarket order books for the same fight.

Public market data only, read without an account or key. Nothing here can place an
order. Each poll yields one raw quote record per venue per fight, for the instrument
"the first-listed fighter wins":

- its ask ladder is what it costs to buy that fighter;
- its bid ladder is one dollar minus what it costs to buy the opponent, because on a
  two-outcome market selling one fighter is the same trade as buying the other.

So "buy on one venue, sell on the other" in the engine is "buy each fighter on a
different venue" in practice, and a positive net is what a pair of contracts would lock
in if both venues settle the fight the same way.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from fightprob.data.names import char_dice
from fightprob.edge.domain import ExperimentConfig, FeeKind, FeeSchedule, FillPolicy
from fightprob.markets.books import Level, kalshi_buy_ladder, polymarket_buy_ladders
from fightprob.markets.kalshi import KalshiPublic
from fightprob.markets.market_map import parse_event_ticker
from fightprob.markets.matching import match_fights
from fightprob.markets.polymarket import PolymarketFight, PolymarketPublic
from fightprob.markets.units import COUNT_SCALE, PRICE_SCALE

Json = dict[str, Any]
KALSHI, POLYMARKET = "KALSHI", "POLYMARKET"
WINNER_SERIES = "KXUFCFIGHT"
EXACT_MATCHES = ("full_name", "last_name")

# Taker fees as published by each venue; both are rate x contracts x price x (1 - price).
# Kalshi rounds up to the cent (fee schedule of 7 July 2026). Polymarket's sports rate is
# read from each market and was 0.05 on 12 October 2026.
KALSHI_FEE = FeeSchedule(FeeKind.QUADRATIC, Decimal("0.07"), Decimal("0.01"))
POLYMARKET_FEE = FeeSchedule(FeeKind.QUADRATIC, Decimal("0.05"), Decimal("0.0001"))

PROVENANCE: Json = {
    "source": "Kalshi and Polymarket public market-data APIs, read without an account",
    "endpoints": [
        "api.elections.kalshi.com/trade-api/v2/events, /markets/{ticker}/orderbook",
        "gamma-api.polymarket.com/events",
        "clob.polymarket.com/book",
    ],
    "usage": "displayed order books at the moment of each poll; research use, not redistributed",
    "caveats": [
        "A pair across the two venues is not riskless: a cancelled fight settles 50-50 on "
        "Polymarket and at a 'fair price' on Kalshi, and their postponement windows differ.",
        "Books are polled, not streamed; anything between two polls is not seen.",
        "Whether the owner can trade on a venue at all is not checked here.",
    ],
}


def venue_config() -> ExperimentConfig:
    """Defaults suited to polled prediction-market books; every value can be overridden.

    Contracts pay one dollar, so quantities are contracts and the edge is dollars per
    contract. Books are polled seconds apart, hence the wider age and skew limits.
    """
    return ExperimentConfig(
        max_quote_age_ms=15_000,
        max_cross_venue_skew_ms=5_000,
        max_quantity=Decimal(100),
        slippage_bps_per_leg=Decimal(0),
        latency_ms=500,
        min_net_edge=Decimal("0.01"),
        fill_policy=FillPolicy.DEPTH_AWARE,
        max_inventory_abs=Decimal(1000),
        episode_gap_ms=60_000,
        # Kalshi's quote merges a fighter's own market with the opponent's, and the two
        # can overlap by a cent. That is displayed liquidity, not corrupt data.
        allow_crossed=True,
        venue_fees={KALSHI: KALSHI_FEE, POLYMARKET: POLYMARKET_FEE},
    )


@dataclass(frozen=True)
class KalshiFight:
    event_ticker: str
    event_date: date
    fighter_a: str
    fighter_b: str
    ticker_a: str
    ticker_b: str


@dataclass(frozen=True)
class MappedFight:
    """One fight on both venues. The instrument is "fighter A wins", A being Kalshi's first."""

    instrument_id: str
    kalshi: KalshiFight
    polymarket: PolymarketFight
    match: str  # how the two listings were matched: full_name, last_name or letters
    polymarket_a_is_first: bool  # whether Polymarket's first outcome is fighter A

    def mapping_row(self) -> Json:
        return {
            "instrument_id": self.instrument_id,
            "match": self.match,
            "fighter_a": self.kalshi.fighter_a,
            "fighter_b": self.kalshi.fighter_b,
            "kalshi_event": self.kalshi.event_ticker,
            "kalshi_ticker_a": self.kalshi.ticker_a,
            "kalshi_ticker_b": self.kalshi.ticker_b,
            "polymarket_slug": self.polymarket.slug,
            "polymarket_condition": self.polymarket.condition_id,
            "polymarket_outcomes": [self.polymarket.fighter_a, self.polymarket.fighter_b],
            "polymarket_fee_rate": self.polymarket.fee_rate,
            "polymarket_start": self.polymarket.start_ts.isoformat()
            if self.polymarket.start_ts
            else None,
        }


def kalshi_open_fights(client: KalshiPublic, series: str = WINNER_SERIES) -> list[KalshiFight]:
    """Open winner events that have exactly one active market per fighter."""
    fights = []
    for event in client.open_events(series):
        markets = sorted(
            (m for m in event.get("markets") or [] if m.get("status") == "active"),
            key=lambda m: m["ticker"],
        )
        if len(markets) != 2:
            continue
        first, second = markets
        fights.append(
            KalshiFight(
                event_ticker=event["event_ticker"],
                event_date=parse_event_ticker(event["event_ticker"]).event_date,
                fighter_a=first["yes_sub_title"],
                fighter_b=second["yes_sub_title"],
                ticker_a=first["ticker"],
                ticker_b=second["ticker"],
            )
        )
    return fights


def map_fights(
    kalshi_fights: list[KalshiFight],
    polymarket_fights: list[PolymarketFight],
    *,
    allow_fuzzy: bool = False,
) -> tuple[list[MappedFight], list[Json]]:
    """Pair the venues' listings of the same fight; return (mapped, left out).

    Identical full names or identical family names within two days are accepted. A
    match found only by letter overlap is a guess, so it is left out and reported
    unless `allow_fuzzy` is set. Either way the method is recorded with the mapping.
    """
    by_ticker = {fight.event_ticker: fight for fight in kalshi_fights}
    by_slug = {fight.slug: fight for fight in polymarket_fights}

    def listing(key: str, value: str, fight: KalshiFight | PolymarketFight) -> Json:
        return {key: value, "fighter_a": fight.fighter_a, "fighter_b": fight.fighter_b,
                "event_date": fight.event_date}  # fmt: skip

    matched = match_fights(
        [listing("slug", fight.slug, fight) for fight in polymarket_fights],
        [listing("event_ticker", fight.event_ticker, fight) for fight in kalshi_fights],
        seeker_id="slug",
        pool_id="event_ticker",
    )
    mapped, skipped = [], []
    for slug, (row, how) in sorted(matched.items()):
        listed, poly = by_ticker[row["event_ticker"]], by_slug[slug]
        if how not in EXACT_MATCHES and not allow_fuzzy:
            skipped.append(
                {"kalshi_event": listed.event_ticker, "polymarket_slug": slug, "match": how,
                 "reason": "matched by letter overlap only; pass --allow-fuzzy to include"}
            )  # fmt: skip
            continue
        # Which Polymarket outcome is fighter A? Score both whole assignments; judging one
        # name alone can pick the wrong fighter when the two share a family name.
        straight = char_dice(poly.fighter_a, listed.fighter_a) + char_dice(
            poly.fighter_b, listed.fighter_b
        )
        crossed = char_dice(poly.fighter_a, listed.fighter_b) + char_dice(
            poly.fighter_b, listed.fighter_a
        )
        if straight == crossed:
            skipped.append(
                {"kalshi_event": listed.event_ticker, "polymarket_slug": slug, "match": how,
                 "reason": "cannot tell which Polymarket outcome is which fighter"}
            )  # fmt: skip
            continue
        mapped.append(
            MappedFight(
                instrument_id=f"{listed.event_ticker}:{listed.fighter_a} wins",
                kalshi=listed,
                polymarket=poly,
                match=how,
                polymarket_a_is_first=straight > crossed,
            )
        )
    return mapped, skipped


def _decimal_levels(ladder: list[Level], *, complement: bool) -> list[list[str]]:
    """A buy ladder as [price, size] strings; `complement` turns it into the other side's bids."""
    rows = []
    for level in ladder:
        price = PRICE_SCALE - level.price_e4 if complement else level.price_e4
        rows.append(
            [
                format(Decimal(price) / PRICE_SCALE, "f"),
                format(Decimal(level.size_e2) / COUNT_SCALE, "f"),
            ]
        )
    return rows


def _record(
    fight: MappedFight, venue: str, poll: int, observed_at: datetime, source_at: datetime | None,
    buy_a: list[Level], buy_b: list[Level],
) -> Json:  # fmt: skip
    asks = _decimal_levels(buy_a, complement=False)
    bids = _decimal_levels(buy_b, complement=True)  # best bid first: the cheapest opponent
    return {
        "source_key": f"{venue}|{fight.instrument_id}|{poll:06d}|{observed_at.isoformat()}",
        "instrument": fight.instrument_id,
        "venue": venue,
        "observed_at": observed_at.isoformat(),
        "source_at": source_at.isoformat() if source_at else None,
        "bid_price": bids[0][0] if bids else None,
        "bid_size": bids[0][1] if bids else None,
        "ask_price": asks[0][0] if asks else None,
        "ask_size": asks[0][1] if asks else None,
        "bid_levels": bids,
        "ask_levels": asks,
        "currency": "USD",
        "sequence_no": poll,
    }


def _utc_now() -> datetime:
    return datetime.now(UTC)


def poll_fight(
    kalshi: KalshiPublic,
    polymarket: PolymarketPublic,
    fight: MappedFight,
    poll: int,
    clock: Callable[[], datetime] = _utc_now,
) -> list[Json]:
    """Both venues' records for one fight, timed when each book was received. Raises if
    either book cannot be read, so a fight is never half-recorded."""
    book_a = kalshi.orderbook(fight.kalshi.ticker_a)
    book_b = kalshi.orderbook(fight.kalshi.ticker_b)
    on_kalshi = _record(
        fight, KALSHI, poll, clock(), None,
        kalshi_buy_ladder(book_a, book_b), kalshi_buy_ladder(book_b, book_a),
    )  # fmt: skip
    book = polymarket.book(fight.polymarket.token_a)
    first, second = polymarket_buy_ladders(book)
    buy_a, buy_b = (first, second) if fight.polymarket_a_is_first else (second, first)
    stamp = str(book.get("timestamp") or "")
    source_at = datetime.fromtimestamp(int(stamp) / 1000, UTC) if stamp.isdigit() else None
    return [on_kalshi, _record(fight, POLYMARKET, poll, clock(), source_at, buy_a, buy_b)]


def poll_books(
    kalshi: KalshiPublic,
    polymarket: PolymarketPublic,
    fights: list[MappedFight],
    poll: int,
    clock: Callable[[], datetime] = _utc_now,
) -> Iterator[Json]:
    """One raw quote record per venue per fight, timed when each book was received."""
    for fight in fights:
        yield from poll_fight(kalshi, polymarket, fight, poll, clock)


# What a venue can answer with when a book is gone or the network is down: an HTTP error
# after the client's own retries, or a body that is not JSON.
BOOK_ERRORS = (httpx.HTTPError, ValueError)
MAX_FIGHT_FAILURES = 3  # unreadable polls in a row before a fight is given up on


@dataclass
class SnapshotRun:
    polls: int = 0  # complete polls
    records: int = 0
    skipped: int = 0  # fight-polls left out because a book could not be read
    dropped: list[str] = field(default_factory=list)  # fights given up on
    stopped: str = ""
    error: str | None = None  # an unexpected error that ended the run


def record_books(
    kalshi: KalshiPublic,
    polymarket: PolymarketPublic,
    fights: list[MappedFight],
    out: Path,
    *,
    polls: int,
    interval_s: float,
    clock: Callable[[], datetime] = _utc_now,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> SnapshotRun:
    """Poll the books `polls` times, appending every record to `out` (JSONL) as soon as
    it is read, so a run that ends badly keeps everything before.

    A fight whose book cannot be read is skipped for that poll and dropped after
    `MAX_FIGHT_FAILURES` in a row (a settled market's book goes away). The run ends after
    `polls` polls, when no fight is left, on Ctrl-C, or on any other error, which is kept
    in `error` rather than raised.
    """
    run = SnapshotRun()
    active, failures = list(fights), dict.fromkeys((f.instrument_id for f in fights), 0)
    with out.open("a", encoding="utf-8") as handle:
        try:
            for poll in range(polls):
                if poll:
                    sleep(interval_s)
                for fight in list(active):
                    name = fight.instrument_id
                    try:
                        records = poll_fight(kalshi, polymarket, fight, poll, clock)
                    except BOOK_ERRORS as error:
                        run.skipped += 1
                        failures[name] += 1
                        log(f"poll {poll}: {name}: {type(error).__name__}: {error}")
                        if failures[name] >= MAX_FIGHT_FAILURES:
                            active.remove(fight)
                            run.dropped.append(name)
                            log(f"{name}: dropped after {MAX_FIGHT_FAILURES} failed polls in a row")
                        continue
                    failures[name] = 0
                    handle.writelines(json.dumps(record) + "\n" for record in records)
                    handle.flush()
                    run.records += len(records)
                run.polls += 1
                if not active:
                    run.stopped = "no fight left to poll"
                    break
            else:
                run.stopped = f"{polls} polls done"
        except KeyboardInterrupt:
            run.stopped = "stopped by hand"
        except Exception as error:  # keep what was recorded; the caller reports it
            run.stopped, run.error = "an unexpected error", f"{type(error).__name__}: {error}"
    return run


def fees_for(fights: list[MappedFight]) -> dict[str, FeeSchedule]:
    """Venue fees for a set of fights, using the highest Polymarket rate among them."""
    rates = [Decimal(str(fight.polymarket.fee_rate)) for fight in fights]
    polymarket = FeeSchedule(
        FeeKind.QUADRATIC, max(rates, default=POLYMARKET_FEE.rate), POLYMARKET_FEE.quantum
    )
    return {KALSHI: KALSHI_FEE, POLYMARKET: polymarket}
