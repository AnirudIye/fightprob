import dataclasses
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx

from fightprob.edge.domain import Decision, OrderStatus, Side
from fightprob.edge.ingest import normalise
from fightprob.edge.simulate import simulate
from fightprob.edge.venues import (
    KALSHI,
    POLYMARKET,
    fees_for,
    kalshi_open_fights,
    map_fights,
    poll_books,
    venue_config,
)
from fightprob.markets.books import Level, kalshi_buy_ladder, polymarket_buy_ladders
from fightprob.markets.kalshi import KalshiPublic
from fightprob.markets.matching import match_fights, same_fighter
from fightprob.markets.polymarket import PolymarketPublic, parse_fight

Json = dict[str, Any]
EVENT = "KXUFCFIGHT-26OCT10ALLDUN"
NOW = datetime(2026, 10, 10, 23, 0, tzinfo=UTC)

# Kalshi shows resting bids only. In Allen's market a NO bid at 0.54 offers YES at 0.46.
ALLEN_BOOK: Json = {
    "orderbook_fp": {"yes_dollars": [["0.4400", "50.00"]], "no_dollars": [["0.5400", "10.00"]]}
}
DUNCAN_BOOK: Json = {
    "orderbook_fp": {"yes_dollars": [["0.5200", "20.00"]], "no_dollars": [["0.4500", "30.00"]]}
}
# Polymarket lists Duncan first here, the opposite order to Kalshi, and rates Allen higher.
DUNCAN_TOKEN_BOOK: Json = {
    "timestamp": "1791673200250",
    "asks": [{"price": "0.50", "size": "100"}, {"price": "0.48", "size": "40"}],
    "bids": [{"price": "0.46", "size": "25.559"}],
}
GAMMA_EVENT: Json = {
    "slug": "ufc-chr1-bre2-2026-10-10",
    "title": "UFC Fight Night: Chris Duncan vs. Brendan Allen (Middleweight, Main Card)",
    "startTime": "2026-10-11T02:00:00Z",
    "endDate": "2026-10-11T03:59:59.999Z",
    "markets": [
        {"sportsMarketType": "ufc_go_the_distance", "outcomes": '["Yes", "No"]'},
        {
            "sportsMarketType": "moneyline",
            "conditionId": "0xabc",
            "outcomes": '["Chris Duncan", "Brendan Allen"]',
            "clobTokenIds": '["111", "222"]',
            "gameStartTime": "2026-10-11 02:00:00+00",
            "feeSchedule": {"exponent": 1, "rate": 0.05, "takerOnly": True},
            "feesEnabled": True,
            "acceptingOrders": True,
            "description": 'If the fight is declared a draw ... this market will resolve "50-50."',
        },
    ],
}


def _clients() -> tuple[KalshiPublic, PolymarketPublic]:
    def market(suffix: str, name: str) -> Json:
        return {"ticker": f"{EVENT}-{suffix}", "yes_sub_title": name, "status": "active"}

    def kalshi_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        assert request.method == "GET"  # the adapter only ever reads
        if path == "/events":
            assert request.url.params["status"] == "open"
            markets = [market("DUN", "Chris Duncan"), market("ALL", "Brendan Allen")]
            return httpx.Response(
                200, json={"events": [{"event_ticker": EVENT, "markets": markets}]}
            )
        if path == f"/markets/{EVENT}-ALL/orderbook":
            return httpx.Response(200, json=ALLEN_BOOK)
        if path == f"/markets/{EVENT}-DUN/orderbook":
            return httpx.Response(200, json=DUNCAN_BOOK)
        return httpx.Response(404)

    def polymarket_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        if request.url.host == "gamma-api.polymarket.com":
            assert request.url.params["closed"] == "false"
            return httpx.Response(200, json=[GAMMA_EVENT, {"slug": "futures", "markets": []}])
        if request.url.host == "clob.polymarket.com":
            assert request.url.params["token_id"] == "111"
            return httpx.Response(200, json=DUNCAN_TOKEN_BOOK)
        return httpx.Response(404)

    kalshi = KalshiPublic(
        httpx.Client(base_url="https://test", transport=httpx.MockTransport(kalshi_handler)),
        min_interval_s=0.0,
    )
    polymarket = PolymarketPublic(
        httpx.Client(transport=httpx.MockTransport(polymarket_handler)), min_interval_s=0.0
    )
    return kalshi, polymarket


def test_kalshi_ladder_merges_both_ways_of_buying_a_fighter() -> None:
    # YES on Allen against NO bids at 0.54, then NO on Duncan against YES bids at 0.52.
    assert kalshi_buy_ladder(ALLEN_BOOK, DUNCAN_BOOK) == [Level(4600, 1000), Level(4800, 2000)]
    assert kalshi_buy_ladder(DUNCAN_BOOK, ALLEN_BOOK) == [Level(5500, 3000), Level(5600, 5000)]
    assert kalshi_buy_ladder({}, {}) == []


def test_polymarket_ladders_come_from_one_shared_book() -> None:
    duncan, allen = polymarket_buy_ladders(DUNCAN_TOKEN_BOOK)
    assert duncan == [Level(4800, 4000), Level(5000, 10_000)]  # cheapest first
    assert allen == [Level(5400, 2555)]  # a 0.46 bid for Duncan; size rounded down


def test_parse_fight_reads_the_winner_market() -> None:
    fight = parse_fight(GAMMA_EVENT)
    assert fight is not None
    assert (fight.fighter_a, fight.token_a, fight.fighter_b, fight.token_b) == (
        "Chris Duncan", "111", "Brendan Allen", "222",
    )  # fmt: skip
    assert fight.event_date == date(2026, 10, 11)
    assert fight.start_ts == datetime(2026, 10, 11, 2, tzinfo=UTC)
    assert fight.fee_rate == 0.05
    assert parse_fight({"slug": "futures", "markets": [{"sportsMarketType": None}]}) is None


def _listed(key: str, value: str, a: str, b: str, day: date) -> Json:
    return {key: value, "fighter_a": a, "fighter_b": b, "event_date": day}


def test_matching_handles_respelled_and_reordered_names() -> None:
    pool = [
        _listed("id", "k1", "Yadong Song", "Sean O'Malley", date(2026, 1, 24)),
        _listed("id", "k2", "Brendan Allen", "Chris Duncan", date(2026, 10, 10)),
    ]
    seekers = [
        _listed("slug", "p1", "Sean O'Malley", "Song Yadong", date(2026, 1, 25)),
        _listed("slug", "p2", "Brendan Allen", "Chris Duncan", date(2026, 3, 1)),
    ]
    matched = match_fights(seekers, pool, seeker_id="slug", pool_id="id")
    # "Song Yadong" is only a reordering, so it is caught by the letter-overlap pass.
    # The second pair is months apart, so it is a different fight.
    assert {slug: (row["id"], how) for slug, (row, how) in matched.items()} == {
        "p1": ("k1", "letters")
    }
    assert same_fighter("Song Yadong", "Yadong Song", "Sean O'Malley")
    assert not same_fighter("Chris Duncan", "Brendan Allen", "Christian Leroy Duncan")


def test_fights_are_mapped_by_name_and_guesses_are_left_out_unless_allowed() -> None:
    kalshi, polymarket = _clients()
    (listed,) = kalshi_open_fights(kalshi)
    assert (listed.fighter_a, listed.fighter_b) == ("Brendan Allen", "Chris Duncan")
    assert listed.event_date == date(2026, 10, 10)
    (poly,) = polymarket.fights(closed=False)
    (fight,), left_out = map_fights([listed], [poly])
    assert left_out == [] and fight.match == "full_name"
    assert fight.instrument_id == f"{EVENT}:Brendan Allen wins"
    assert fight.polymarket_a_is_first is False  # Polymarket lists Duncan first
    row = fight.mapping_row()
    assert (row["kalshi_ticker_a"], row["polymarket_condition"]) == (f"{EVENT}-ALL", "0xabc")

    respelled = dataclasses.replace(listed, fighter_a="Allen Brendan", fighter_b="Duncan Chris")
    mapped, left_out = map_fights([respelled], [poly])
    assert mapped == [] and left_out[0]["match"] == "letters"
    mapped, left_out = map_fights([respelled], [poly], allow_fuzzy=True)
    assert [m.match for m in mapped] == ["letters"] and left_out == []


def test_books_become_quotes_and_a_cross_venue_gap_is_simulated_with_venue_fees() -> None:
    kalshi, polymarket = _clients()
    fights, _ = map_fights(kalshi_open_fights(kalshi), polymarket.fights(closed=False))
    ticks = iter(NOW + timedelta(milliseconds=200 * index) for index in range(10))
    records = list(poll_books(kalshi, polymarket, fights, 0, clock=lambda: next(ticks)))
    on_kalshi, on_polymarket = records
    assert (on_kalshi["venue"], on_polymarket["venue"]) == (KALSHI, POLYMARKET)
    # "Allen wins": buy him at the asks; sell him by buying Duncan, at one dollar minus that.
    assert on_kalshi["ask_levels"] == [["0.46", "10"], ["0.48", "20"]]
    assert on_kalshi["bid_levels"] == [["0.45", "30"], ["0.44", "50"]]
    assert on_polymarket["ask_levels"] == [["0.54", "25.55"]]
    assert on_polymarket["bid_levels"] == [["0.52", "40"], ["0.5", "100"]]
    assert (on_kalshi["bid_price"], on_kalshi["ask_price"]) == ("0.45", "0.46")
    assert on_polymarket["source_at"] == "2026-10-10T23:00:00.250000+00:00"

    ingested = normalise(records, "venues-test")
    assert ingested.rejections == [] and len(ingested.quotes) == 2
    config = dataclasses.replace(venue_config(), venue_fees=fees_for(fights))
    result = simulate(ingested.quotes, config)
    (candidate,) = [
        o for o in result.observations if o.decision is Decision.COST_ADJUSTED_CANDIDATE
    ]
    assert (candidate.buy_venue_id, candidate.sell_venue_id) == (KALSHI, POLYMARKET)
    assert (candidate.buy_ask, candidate.sell_bid, candidate.quantity) == (
        Decimal("0.46"),
        Decimal("0.52"),
        Decimal(10),
    )
    assert candidate.buy_fee == Decimal("0.18")  # 0.07 x 10 x 0.46 x 0.54, up to the cent
    assert candidate.sell_fee == Decimal("0.1248")  # 0.05 x 10 x 0.52 x 0.48
    assert candidate.net_pnl == Decimal("0.2952")
    (order,) = result.orders
    assert order.status is OrderStatus.FILLED and order.order.quantity == 10
    assert {(f.venue_id, f.side, f.price) for f in result.fills} == {
        (KALSHI, Side.BUY, Decimal("0.46")),
        (POLYMARKET, Side.SELL, Decimal("0.52")),
    }
    assert result.net_pnl == Decimal("0.2952") and result.max_residual == 0


def test_fighters_sharing_a_family_name_are_oriented_by_both_names() -> None:
    kalshi, polymarket = _clients()
    (listed,) = kalshi_open_fights(kalshi)
    (poly,) = polymarket.fights(closed=False)
    silvas = dataclasses.replace(listed, fighter_a="Anderson Silva", fighter_b="Claudio Silva")
    same_order = dataclasses.replace(poly, fighter_a="A. Silva", fighter_b="C. Silva")
    (fight,), _ = map_fights([silvas], [same_order])
    assert fight.match == "last_name" and fight.polymarket_a_is_first is True
    swapped = dataclasses.replace(poly, fighter_a="C. Silva", fighter_b="A. Silva")
    (fight,), _ = map_fights([silvas], [swapped])
    assert fight.polymarket_a_is_first is False
    # When the names cannot separate the two outcomes, the fight is left out, not guessed.
    twins = dataclasses.replace(poly, fighter_a="Silva", fighter_b="Silva")
    mapped, left_out = map_fights([silvas], [twins])
    assert mapped == [] and "which fighter" in left_out[0]["reason"]
