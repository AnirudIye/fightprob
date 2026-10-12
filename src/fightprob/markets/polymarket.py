"""Read-only client for Polymarket's public market data. No account or key is used.

Three public services are read: Gamma (events and market metadata), the CLOB (order
books) and the data API (trade prints). Nothing here can place an order.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import httpx

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"
DATA_URL = "https://data-api.polymarket.com"
PAGE_LIMIT = 100
_RETRY_STATUS = {429, 500, 502, 503, 504}

Json = dict[str, Any]


@dataclass(frozen=True)
class PolymarketFight:
    """The winner ("moneyline") market of one fight."""

    slug: str
    title: str
    condition_id: str
    fighter_a: str  # outcome 0
    fighter_b: str  # outcome 1
    token_a: str
    token_b: str
    event_date: date  # UTC date of the scheduled start
    start_ts: datetime | None
    fee_rate: float  # taker fee = shares x rate x price x (1 - price); makers pay nothing
    accepting_orders: bool
    rules: str


def parse_fight(event: Json) -> PolymarketFight | None:
    """Pull the winner market out of a Gamma event, or None if the event is not a fight."""
    winners = [m for m in event.get("markets") or [] if m.get("sportsMarketType") == "moneyline"]
    if len(winners) != 1:
        return None
    market = winners[0]
    outcomes = json.loads(market.get("outcomes") or "[]")
    tokens = json.loads(market.get("clobTokenIds") or "[]")
    if len(outcomes) != 2 or len(tokens) != 2:
        return None
    started = market.get("gameStartTime") or event.get("startTime")
    start_ts = (
        datetime.fromisoformat(started.replace(" ", "T").replace("+00", "+00:00"))
        if started
        else None
    )
    fallback = datetime.fromisoformat(event["endDate"]) if event.get("endDate") else None
    when = start_ts or fallback
    if when is None:
        return None
    schedule = market.get("feeSchedule") or {}
    return PolymarketFight(
        slug=event["slug"],
        title=event.get("title") or "",
        condition_id=market["conditionId"],
        fighter_a=outcomes[0],
        fighter_b=outcomes[1],
        token_a=tokens[0],
        token_b=tokens[1],
        event_date=when.date(),
        start_ts=start_ts,
        fee_rate=float(schedule.get("rate") or 0.0) if market.get("feesEnabled") else 0.0,
        accepting_orders=bool(market.get("acceptingOrders")),
        rules=market.get("description") or "",
    )


class PolymarketPublic:
    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        min_interval_s: float = 0.1,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client or httpx.Client(timeout=30.0)
        self._min_interval_s = min_interval_s
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._last_request = float("-inf")
        self.requests_made = 0

    def close(self) -> None:
        self._client.close()

    def _get(self, url: str, params: dict[str, str | int]) -> Any:
        for attempt in range(self._max_retries + 1):
            wait = self._min_interval_s - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = self._clock()
            self.requests_made += 1
            try:
                response = self._client.get(url, params=params)
            except httpx.TransportError:
                if attempt == self._max_retries:
                    raise
                self._sleep(min(2.0**attempt, 30.0))
                continue
            if response.status_code in _RETRY_STATUS and attempt < self._max_retries:
                self._sleep(min(2.0**attempt, 30.0))
                continue
            response.raise_for_status()
            return response.json()
        raise AssertionError("unreachable")

    def fight_events(self, *, closed: bool = False, tag: str = "ufc") -> Iterator[Json]:
        """Every Gamma event with the given tag, newest first, paged by offset."""
        offset = 0
        while True:
            page = self._get(
                f"{GAMMA_URL}/events",
                {
                    "tag_slug": tag,
                    "closed": "true" if closed else "false",
                    "limit": PAGE_LIMIT,
                    "offset": offset,
                    "order": "startDate",
                    "ascending": "false",
                },
            )
            if not page:
                return
            yield from page
            if len(page) < PAGE_LIMIT:
                return
            offset += PAGE_LIMIT

    def fights(self, *, closed: bool = False) -> list[PolymarketFight]:
        parsed = (parse_fight(event) for event in self.fight_events(closed=closed))
        return [fight for fight in parsed if fight is not None]

    def book(self, token_id: str) -> Json:
        """Order book of one outcome token: `bids` and `asks` as price/size strings."""
        book: Json = self._get(f"{CLOB_URL}/book", {"token_id": token_id})
        return book

    def trades(
        self, condition_id: str, *, page: int = 500, max_trades: int = 100_000
    ) -> Iterator[Json]:
        """Trade prints of a market from the data API, newest first.

        The API refuses offsets beyond roughly 10,000, so for the busiest markets only the
        most recent trades can be read. Those cover the fight itself; what is lost is
        early pre-fight trading.
        """
        offset = 0
        while offset < max_trades:
            try:
                batch = self._get(
                    f"{DATA_URL}/trades", {"market": condition_id, "limit": page, "offset": offset}
                )
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 400 and offset > 0:
                    return  # past the deepest offset the API serves
                raise
            if not batch:
                return
            yield from batch
            if len(batch) < page:
                return
            offset += page
