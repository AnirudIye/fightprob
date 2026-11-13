from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from fightprob.markets.polymarket import PolymarketFight, PolymarketPublic
from fightprob.markets.polymarket_tape import (
    backfill,
    fights_frame,
    link_fights,
    load_trades,
    trades_frame,
)

Json = dict[str, Any]


def _market(slug: str, first: str, second: str, day: date = date(2026, 10, 10)) -> PolymarketFight:
    return PolymarketFight(
        slug=slug, title=f"{first} vs. {second}", condition_id=f"0x{slug}", fighter_a=first,
        fighter_b=second, token_a="1", token_b="2", event_date=day,
        start_ts=datetime(day.year, day.month, day.day, 22, tzinfo=UTC), fee_rate=0.05,
        accepting_orders=False, rules="",
    )  # fmt: skip


def _print(seconds: int, outcome: int, side: str, price: float, size: float) -> Json:
    stamp = int(datetime(2026, 10, 11, 1, 0, tzinfo=UTC).timestamp()) + seconds
    return {
        "timestamp": stamp,
        "outcome_index": outcome,
        "side": side,
        "price": price,
        "size": size,
    }


class _Client:
    def __init__(self, fights: list[PolymarketFight], trades: dict[str, list[Json]]) -> None:
        self._fights, self._trades = fights, trades
        self.asked: list[str] = []

    def fights(self, *, closed: bool = False) -> list[PolymarketFight]:
        assert closed
        return self._fights

    def trades(self, condition_id: str) -> list[Json]:
        self.asked.append(condition_id)
        return self._trades[condition_id]


def test_trades_are_stored_in_fixed_point_and_time_order() -> None:
    frame = trades_frame("s", [_print(5, 1, "SELL", 0.37, 12.349), _print(0, 0, "BUY", 0.615, 3)])
    assert frame["ts"].is_sorted()
    assert frame.row(0, named=True) == {
        "slug": "s", "ts": datetime(2026, 10, 11, 1, 0, tzinfo=UTC), "outcome_index": 0,
        "taker_bought": True, "price_e4": 6150, "size_e2": 300,
    }  # fmt: skip
    # Size is rounded down, so the tape never overstates what traded.
    assert frame["size_e2"][1] == 1234 and frame["taker_bought"][1] is False


def test_a_print_the_api_could_not_tie_to_an_outcome_is_left_out() -> None:
    frame = trades_frame("s", [_print(0, 999, "BUY", 0.5, 1), _print(1, 1, "BUY", 0.4, 2)])
    assert frame["outcome_index"].to_list() == [1]


def test_trades_follow_the_cursor_to_the_last_page() -> None:
    asked: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/trades"
        asked.append(dict(request.url.params))
        if "cursor" not in request.url.params:
            page = {"data": [_print(1, 0, "BUY", 0.6, 1)], "pagination": {"next_cursor": "c1"}}
        else:
            page = {"data": [_print(0, 1, "SELL", 0.4, 2)], "pagination": {"next_cursor": None}}
        return httpx.Response(200, json=page)

    client = PolymarketPublic(
        httpx.Client(transport=httpx.MockTransport(handler)), min_interval_s=0
    )
    assert [t["outcome_index"] for t in client.trades("0xabc", page=1)] == [0, 1]
    assert asked == [
        {"condition": "0xabc", "limit": "1"},
        {"condition": "0xabc", "limit": "1", "cursor": "c1"},  # the same filter on every page
    ]


def test_backfill_writes_each_fight_once_and_skips_what_is_on_disk(tmp_path: Path) -> None:
    fights = [_market("one", "Ann Lee", "Bea Roy"), _market("two", "Cy Poe", "Di Fox")]
    trades = {"0xone": [_print(0, 0, "BUY", 0.6, 10)], "0xtwo": []}
    client = _Client(fights, trades)
    assert backfill(client, tmp_path, log=lambda _: None) == (2, 1)  # type: ignore[arg-type]
    assert pl.read_parquet(tmp_path / "fights.parquet")["slug"].to_list() == ["one", "two"]
    assert load_trades(tmp_path).height == 1

    again = _Client(fights, trades)
    assert backfill(again, tmp_path, log=lambda _: None) == (0, 0)  # type: ignore[arg-type]
    assert again.asked == []
    assert backfill(again, tmp_path, refresh=True, limit=1, log=lambda _: None) == (1, 1)  # type: ignore[arg-type]
    assert len(again.asked) == 1


def _fight_table(rows: list[tuple[str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"fight_id": fight, "fighter_a": first, "fighter_b": second,
             "event_date": date(2026, 10, 10)}
            for fight, first, second in rows
        ]
    )  # fmt: skip


def test_markets_are_linked_by_exact_names_and_oriented_to_fighter_a() -> None:
    fights = _fight_table(
        [
            ("f1", "Brendan Allen", "Christian Leroy Duncan"),
            ("f2", "Loopy Godinez", "Ketlen Souza"),
            ("f3", "Song Yadong", "Petr Yan"),
        ]
    )
    markets = fights_frame(
        [
            _market("straight", "Brendan Allen", "Christian Leroy Duncan"),
            # Listed the other way round, a day later in UTC, with a different first name.
            _market("crossed", "Ketlen Souza", "Lupita Godinez", date(2026, 10, 11)),
            # Only letter overlap matches this one: a guess, so it is left out.
            _market("guess", "Yadong Song", "Peter Yan"),
            _market("elsewhere", "Nobody Here", "Someone Else"),
        ]
    )
    links = link_fights(fights, markets)
    assert links.select("fight_id", "slug", "match", "first_is_a").rows() == [
        ("f1", "straight", "full_name", True),
        ("f2", "crossed", "last_name", False),
    ]
    assert links["fee_rate"].to_list() == [0.05, 0.05]


def test_fighters_sharing_a_family_name_are_oriented_by_both_names() -> None:
    fights = _fight_table([("f1", "Zed Silva", "Abe Silva"), ("f2", "Kim Lee", "Kim Lee")])
    markets = fights_frame(
        [_market("brothers", "Abe Silva", "Zed Silva"), _market("twins", "Kim Lee", "Kim Lee")]
    )
    links = link_fights(fights, markets)
    # The first is told apart by given names; the second cannot be, so it is left out.
    assert links.select("slug", "first_is_a").rows() == [("brothers", False)]
