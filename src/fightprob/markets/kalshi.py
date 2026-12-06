"""Read-only client for Kalshi's public market-data endpoints. No account is needed.

Kalshi splits data into a live tier and a historical tier at a moving cutoff, so
markets and trades are read from both and merged.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
PAGE_LIMIT = 1000
_RETRY_STATUS = {429, 500, 502, 503, 504}

Json = dict[str, Any]


class KalshiPublic:
    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        min_interval_s: float = 0.1,
        max_retries: int = 6,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client or httpx.Client(base_url=BASE_URL, timeout=30.0)
        self._min_interval_s = min_interval_s
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._last_request = float("-inf")
        self.requests_made = 0

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str, params: dict[str, str | int] | None = None) -> Json:
        for attempt in range(self._max_retries + 1):
            wait = self._min_interval_s - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = self._clock()
            self.requests_made += 1
            try:
                response = self._client.get(path, params=params)
            except httpx.TransportError:
                if attempt == self._max_retries:
                    raise
                self._sleep(min(2.0**attempt, 30.0))
                continue
            if response.status_code in _RETRY_STATUS and attempt < self._max_retries:
                retry_after = response.headers.get("retry-after", "")
                delay = float(retry_after) if retry_after.isdigit() else 2.0**attempt
                self._sleep(min(delay, 30.0))
                continue
            response.raise_for_status()
            payload: Json = response.json()
            return payload
        raise AssertionError("unreachable")

    def _pages(self, path: str, key: str, params: dict[str, str | int]) -> Iterator[Json]:
        cursor = ""
        while True:
            query = dict(params, limit=params.get("limit", PAGE_LIMIT))
            if cursor:
                query["cursor"] = cursor
            page = self._get(path, query)
            rows = page.get(key) or []
            yield from rows
            cursor = page.get("cursor") or ""
            if not cursor or not rows:
                return

    def historical_cutoff(self) -> Json:
        return self._get("/historical/cutoff")

    def series(self, series_ticker: str) -> Json:
        series: Json = self._get(f"/series/{series_ticker}")["series"]
        return series

    def events(self, series_ticker: str) -> Iterator[Json]:
        yield from self._pages("/events", "events", {"series_ticker": series_ticker, "limit": 200})

    def open_events(self, series_ticker: str) -> Iterator[Json]:
        """Events still trading, each with its markets nested under `markets`."""
        params: dict[str, str | int] = {
            "series_ticker": series_ticker,
            "status": "open",
            "with_nested_markets": "true",
            "limit": 200,
        }
        yield from self._pages("/events", "events", params)

    def fight_milestones(self, since: str) -> dict[str, str]:
        """UFC fights' live-data milestones starting from `since` (ISO time), by the fight's
        winner event ticker."""
        rows = self._pages(
            "/milestones", "milestones", {"type": "mma_match", "minimum_start_date": since}
        )
        return {
            row["details"]["main_game_event_ticker"]: row["id"]
            for row in rows
            if (row.get("details") or {}).get("main_game_event_ticker")
        }

    def fight_clock(self, milestone_id: str) -> Json:
        """A fight's live state from Kalshi's data provider (OpticOdds), independent of UFC's
        feed: `status`, `current_round` and, once over, the result."""
        found = self._get(f"/live_data/mma_match/milestone/{milestone_id}")
        details: Json = (found.get("live_data") or {}).get("details") or {}
        return details

    def orderbook(self, ticker: str, depth: int = 50) -> Json:
        """Resting bids of a market: `orderbook_fp.yes_dollars` and `no_dollars`."""
        return self._get(f"/markets/{ticker}/orderbook", {"depth": depth})

    def markets(self, event_ticker: str) -> list[Json]:
        """All markets of an event, from the live and historical tiers."""
        merged: dict[str, Json] = {}
        for path in ("/historical/markets", "/markets"):
            for market in self._pages(path, "markets", {"event_ticker": event_ticker}):
                merged[market["ticker"]] = market
        return list(merged.values())

    def trades(
        self, ticker: str, min_ts: int | None = None, max_ts: int | None = None
    ) -> Iterator[Json]:
        """Every public trade of a market, from the live and historical tiers, optionally
        only those between two Unix times."""
        params: dict[str, str | int] = {"ticker": ticker}
        if min_ts is not None:
            params["min_ts"] = min_ts
        if max_ts is not None:
            params["max_ts"] = max_ts
        seen: set[str] = set()
        for path in ("/historical/trades", "/markets/trades"):
            for trade in self._pages(path, "trades", params):
                if trade["trade_id"] not in seen:
                    seen.add(trade["trade_id"])
                    yield trade
