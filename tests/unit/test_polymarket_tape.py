from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.markets.polymarket import PolymarketFight
from fightprob.markets.polymarket_tape import (
    backfill,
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
    return {"timestamp": stamp, "outcomeIndex": outcome, "side": side, "price": price, "size": size}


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
