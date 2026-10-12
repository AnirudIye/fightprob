from datetime import UTC, date, datetime
from typing import Any

from fightprob.markets.books import Level, kalshi_buy_ladder, polymarket_buy_ladders
from fightprob.markets.matching import match_fights, same_fighter
from fightprob.markets.polymarket import parse_fight

Json = dict[str, Any]
EVENT = "KXUFCFIGHT-26OCT10ALLDUN"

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
