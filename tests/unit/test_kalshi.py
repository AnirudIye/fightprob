import httpx

from fightprob.markets.kalshi import KalshiPublic


def _client(handler: httpx.MockTransport, sleeps: list[float] | None = None) -> KalshiPublic:
    recorded = sleeps if sleeps is not None else []
    return KalshiPublic(
        httpx.Client(base_url="https://test", transport=handler),
        min_interval_s=0.0,
        sleep=recorded.append,
    )


def test_events_follow_the_cursor_until_it_is_empty() -> None:
    seen_cursors = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/events"
        assert request.url.params["series_ticker"] == "KXUFCFIGHT"
        cursor = request.url.params.get("cursor", "")
        seen_cursors.append(cursor)
        if cursor == "":
            return httpx.Response(200, json={"events": [{"event_ticker": "A"}], "cursor": "c1"})
        return httpx.Response(200, json={"events": [{"event_ticker": "B"}], "cursor": ""})

    events = list(_client(httpx.MockTransport(handler)).events("KXUFCFIGHT"))
    assert [e["event_ticker"] for e in events] == ["A", "B"]
    assert seen_cursors == ["", "c1"]


def test_trades_merge_historical_and_live_tiers_without_duplicates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["ticker"] == "T"
        if request.url.path == "/historical/trades":
            return httpx.Response(200, json={"trades": [{"trade_id": "1"}, {"trade_id": "2"}]})
        if request.url.path == "/markets/trades":
            return httpx.Response(200, json={"trades": [{"trade_id": "2"}, {"trade_id": "3"}]})
        return httpx.Response(404)

    trades = list(_client(httpx.MockTransport(handler)).trades("T"))
    assert [t["trade_id"] for t in trades] == ["1", "2", "3"]


def test_markets_merge_both_tiers_by_ticker() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/historical/markets":
            return httpx.Response(200, json={"markets": [{"ticker": "E-A", "status": "old"}]})
        return httpx.Response(
            200, json={"markets": [{"ticker": "E-A", "status": "new"}, {"ticker": "E-B"}]}
        )

    markets = _client(httpx.MockTransport(handler)).markets("E")
    assert {m["ticker"]: m.get("status") for m in markets} == {"E-A": "new", "E-B": None}


def test_rate_limited_request_is_retried_after_the_advised_delay() -> None:
    calls = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "3"})
        return httpx.Response(200, json={"series": {"ticker": "KXUFCFIGHT"}})

    client = _client(httpx.MockTransport(handler), sleeps)
    assert client.series("KXUFCFIGHT") == {"ticker": "KXUFCFIGHT"}
    assert len(calls) == 2
    assert sleeps == [3.0]
    assert client.requests_made == 2


def test_fight_clocks_map_winner_events_to_their_live_data() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/milestones":
            assert request.url.params["type"] == "mma_match"
            rows = [
                {"id": "m1", "details": {"main_game_event_ticker": "KXUFCFIGHT-X"}},
                {"id": "m2", "details": {"main_game_event_ticker": "KXUFCFIGHT-Y"}},
            ]
            return httpx.Response(200, json={"milestones": rows, "cursor": ""})
        assert request.url.path == "/live_data/mma_match/milestone/m1"
        return httpx.Response(200, json={"live_data": {"details": {"current_round": 2}}})

    kalshi = _client(httpx.MockTransport(handler))
    ids = kalshi.fight_milestones("2026-12-05T00:00:00Z")
    assert ids == {"KXUFCFIGHT-X": "m1", "KXUFCFIGHT-Y": "m2"}
    assert kalshi.fight_clock("m1") == {"current_round": 2}
