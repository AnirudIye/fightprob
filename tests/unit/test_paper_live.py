import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fightprob.eval.checkpoints import build_checkpoints
from fightprob.markets.books import Level
from fightprob.paper import live

BELL = datetime(2026, 10, 18, 2, 0, tzinfo=UTC)


def _page(rounds: int, red: int = 1, blue: int = 2) -> dict[str, object]:
    def entry(number: int, landed: int) -> dict[str, object]:
        return {
            "RoundNumber": number,
            "Knockdowns": 0,
            "SigStrikesLanded": landed,
            "SigStrikesAttempted": 2 * landed,
            "ControlTime": "1:05",
            "SigHeadStrikesLanded": landed - 1,
            "DistanceTime": "3:00",
            "ClinchTime": "1:00",
            "GroundTime": "1:00",
        }

    return {
        "RoundStats": [
            {"FighterId": blue, "Rounds": [entry(r, 5) for r in range(1, rounds + 1)]},
            {"FighterId": red, "Rounds": [entry(r, 9) for r in range(1, rounds + 1)]},
        ]
    }


def test_round_statistics_are_read_from_the_feed_with_red_as_fighter_a() -> None:
    rows = live.round_rows(_page(2), "f1", a_id=1)
    first = rows.filter((pl.col("round") == 1) & (pl.col("side") == "a")).row(0, named=True)
    assert (first["sig_landed"], first["sig_att"], first["head_landed"]) == (9, 18, 8)
    assert first["ctrl_s"] == 65  # "1:05" on the clock
    assert first["td_landed"] is None  # not in the page: left empty, as in the official table
    assert live.has_round(rows, 2) and not live.has_round(rows, 3)


def test_the_card_puts_the_red_corner_first() -> None:
    event = {
        "StartTime": "2026-10-17T21:00Z",
        "FightCard": [
            {
                "FightId": 13300,
                "RuleSet": {"PossibleRounds": 5},
                "WeightClass": {"Description": "Welterweight"},
                "Fighters": [
                    {
                        "FighterId": 2,
                        "Corner": "Blue",
                        "Name": {"FirstName": "Mike", "LastName": "Malott"},
                    },
                    {
                        "FighterId": 1,
                        "Corner": "Red",
                        "Name": {"FirstName": "Joaquin", "LastName": "Buckley"},
                    },
                ],
            },
        ],
    }
    (row,) = live.card(event).iter_rows(named=True)
    assert (row["fighter_a"], row["a_id"], row["scheduled_rounds"]) == ("Joaquin Buckley", 1, 5)
    assert row["event_date"] == date(2026, 10, 17)
    assert row["weight_class"] == "Welterweight"


def test_yes_is_bought_against_no_bids_and_no_against_yes_bids() -> None:
    book = {
        "orderbook_fp": {
            "yes_dollars": [["0.30", "10"]],
            "no_dollars": [["0.55", "4"], ["0.60", "2"]],
        }
    }
    found = live.ladders(book)
    assert found["yes"] == [Level(4000, 200), Level(4500, 400)]  # 1 - 0.60, 1 - 0.55
    assert found["no"] == [Level(7000, 1000)]


def test_a_take_stops_at_the_limit_and_at_the_cap() -> None:
    ladder = [Level(4000, 100_00), Level(4500, 1000_00), Level(6000, 1000_00)]
    fill = live.take(ladder, limit=0.50, cap=100.0)
    assert fill.contracts == pytest.approx(100 + 60 / 0.45, abs=0.01)
    assert fill.paid == pytest.approx(100.0, abs=0.01)
    assert fill.fee > 0
    assert live.take(ladder, limit=0.30, cap=100.0).contracts == 0


def test_each_rule_reads_its_own_probability_and_closed_rounds_are_skipped() -> None:
    chance = {
        "decision_a": 0.5,
        "decision_b": 0.1,
        "p_distance": 0.6,
        "ends_before_3": None,
        "ends_before_4": 0.2,
        "ends_before_5": 0.3,
    }
    offered: list[dict[str, Any]] = [
        {
            "fight_id": "f1",
            "rule": "decision",
            "ticker": "D",
            "side": "yes",
            "fighter": "a",
            "k": None,
        },
        {"fight_id": "f1", "rule": "lasts", "ticker": "L3", "side": "no", "fighter": None, "k": 3},
        {"fight_id": "f1", "rule": "lasts", "ticker": "L4", "side": "no", "fighter": None, "k": 4},
    ]
    cheap = {"orderbook_fp": {"yes_dollars": [["0.70", "100"]], "no_dollars": [["0.70", "100"]]}}
    rows = live.decide(chance, 2, offered, {"D": cheap, "L3": cheap, "L4": cheap}, cap=50.0)
    assert [row["ticker"] for row in rows] == ["D", "L4"]  # k = 3 is settled at this break
    assert rows[0]["model"] == 0.5 and rows[0]["contracts"] > 0  # ask 0.30 <= 0.5 - 0.1
    assert rows[1]["model"] == pytest.approx(0.8) and rows[1]["contracts"] > 0  # no at 0.30


def _recording(folder: Path, actions: list[tuple[str, int | None, datetime, str | None]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "changes.jsonl").open("w") as handle:
        for index, (kind, number, moment, left) in enumerate(actions):
            action = {
                "ActionId": index,
                "Type": kind,
                "RoundNumber": number,
                "RoundTime": left,
                "Timestamp": moment.isoformat(),
            }
            row = {
                "seen_ts": (moment + timedelta(seconds=5)).isoformat(),
                "change": "added",
                "fight_id": 13300,
                "key": str(index),
                "action": action,
            }
            handle.write(json.dumps(row) + "\n")


def test_the_recording_reveals_entries_only_once_they_are_seen(tmp_path: Path) -> None:
    _recording(
        tmp_path,
        [
            ("round_start", 1, BELL - timedelta(minutes=5), "5:00"),
            ("round_end", 1, BELL, "0:00"),
            ("round_end", 2, BELL + timedelta(minutes=6), "3:10"),
        ],
    )
    recording = live.Recording(tmp_path)
    recording.update(BELL)
    assert recording.fight(13300)["bells"] == {}  # the bell is posted 5 s late
    recording.update(BELL + timedelta(seconds=6))
    state = recording.fight(13300)
    assert state["bells"] == {1: BELL} and not state["over"]
    recording.update(BELL + timedelta(minutes=7))
    assert recording.fight(13300)["over"]  # round 2 ended with 3:10 left: a finish


def _trader(
    tmp_path: Path,
    pages: list[dict[str, object] | None],
    monkeypatch: pytest.MonkeyPatch,
    vision: Any = None,
    rounds: int = 1,
) -> live.Trader:
    """A trader on one fight whose round `rounds` ended at `BELL`, the earlier ones six
    minutes apart before it."""
    _recording(
        tmp_path / "rec",
        [
            action
            for number in range(1, rounds + 1)
            for end in [BELL - timedelta(minutes=6 * (rounds - number))]
            for action in (
                ("round_start", number, end - timedelta(minutes=5), "5:00"),
                ("round_end", number, end, "0:00"),
            )
        ],
    )
    fights = pl.DataFrame(
        {
            "fight_id": ["13300"],
            "live_fight_id": [13300],
            "event_date": [date(2026, 10, 17)],
            "fighter_a": ["Red"],
            "fighter_b": ["Blue"],
            "a_id": [1],
            "b_id": [2],
            "scheduled_rounds": [3],
            "weight_class": ["Welterweight"],
        },
    )
    links = pl.DataFrame(
        {
            "fight_id": ["13300"],
            "event_ticker": ["E"],
            "ticker_a": ["A"],
            "ticker_b": ["B"],
            "match": ["full_name"],
            "close_ts": [None],
        }
    )
    offered = pl.DataFrame(
        {
            "fight_id": ["13300"],
            "rule": ["distance"],
            "ticker": ["DIST"],
            "side": ["yes"],
            "fighter": [None],
            "k": [None],
        },
        schema_overrides={"fighter": pl.String, "k": pl.Int32},
    )
    model = pl.DataFrame(
        {
            "fight_id": ["13300"],
            "after_round": [rounds],
            "p_sim": [0.6],
            "p_distance": [0.7],
            "p_decision": [0.5],
            "decision_a": [0.35],
            "decision_b": [0.35],
            "ends_before_3": [0.3],
        }
    )
    monkeypatch.setattr(live, "chances", lambda models, fight, rounds: model)
    queue = list(pages)
    books = {"orderbook_fp": {"no_dollars": [["0.50", "1000"]]}}  # yes asks at 0.50
    sources = live.Sources(
        fight=lambda _: queue.pop(0) if queue else None,
        book=lambda _: books,
        trades=lambda tickers, start, end: pl.DataFrame(),
    )
    return live.Trader(
        live.Recording(tmp_path / "rec"),
        fights,
        links,
        offered,
        None,  # type: ignore[arg-type]
        sources,
        tmp_path / "out",
        vision=vision,
        log=lambda _: None,
    )


def test_the_trader_waits_for_the_statistics_and_buys_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    trader = _trader(tmp_path, [_page(0), _page(1)], monkeypatch)
    trader.step(BELL + timedelta(seconds=29))
    assert not (tmp_path / "out" / live.ORDERS).exists()  # not yet 30 s after the bell
    trader.step(BELL + timedelta(seconds=30))  # the page has no round 1 yet: try again
    trader.step(BELL + timedelta(seconds=31))  # before the retry is due
    trader.step(BELL + timedelta(seconds=33))
    (order,) = live.read_lines(tmp_path / "out" / live.ORDERS)
    assert order["rule"] == "distance" and order["paid"] == pytest.approx(500.0, abs=0.01)
    (checkpoint,) = live.read_lines(tmp_path / "out" / live.CHECKPOINTS)
    assert checkpoint["status"] == "traded" and checkpoint["prior"] == 0.55
    trader.step(BELL + timedelta(seconds=40))
    assert len(live.read_lines(tmp_path / "out" / live.ORDERS)) == 1  # once per break


def test_a_break_logs_every_round_as_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # UFC revises the figures after the break, earlier rounds included, so all of them are kept.
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    trader = _trader(tmp_path, [_page(2)], monkeypatch, rounds=2)
    trader.step(BELL + timedelta(seconds=30))
    checkpoints = live.read_lines(tmp_path / "out" / live.CHECKPOINTS)
    assert [c["status"] for c in checkpoints] == ["missed", "traded"]  # round 1's break is past
    logged = checkpoints[1]["statistics"]
    assert sorted((row["round"], row["side"]) for row in logged) == [
        (1, "a"), (1, "b"), (2, "a"), (2, "b"),
    ]  # fmt: skip
    assert {row["sig_landed"] for row in logged if row["side"] == "a"} == {9}


def test_statistics_not_posted_in_the_break_are_given_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.5)
    trader = _trader(tmp_path, [_page(0)] * 30, monkeypatch)
    for seconds in range(30, 60):
        trader.step(BELL + timedelta(seconds=seconds))
    (checkpoint,) = live.read_lines(tmp_path / "out" / live.CHECKPOINTS)
    assert checkpoint["status"] == "statistics late"
    assert not (tmp_path / "out" / live.ORDERS).exists()


def test_a_page_with_a_result_is_never_traded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.5)
    trader = _trader(tmp_path, [{**_page(1), "Result": {"Method": "KO/TKO"}}], monkeypatch)
    trader.step(BELL + timedelta(seconds=30))
    assert trader.done[("13300", 1)] == "fight over"
    assert not (tmp_path / "out" / live.ORDERS).exists()


def test_a_fight_without_a_pre_fight_price_is_not_traded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: None)
    trader = _trader(tmp_path, [_page(1)], monkeypatch)
    trader.step(BELL + timedelta(seconds=30))
    (checkpoint,) = live.read_lines(tmp_path / "out" / live.CHECKPOINTS)
    assert checkpoint["status"] == "no pre-fight price"
    assert not (tmp_path / "out" / live.ORDERS).exists()


def test_a_fight_with_no_kalshi_contracts_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_price(self: live.Trader, fight_id: str, first_bell: datetime) -> float:
        raise AssertionError("never asked")

    monkeypatch.setattr(live.Trader, "_prior", no_price)
    trader = _trader(tmp_path, [_page(1)], monkeypatch)
    trader.offered = trader.offered.clear()
    trader.__post_init__()
    trader.step(BELL + timedelta(seconds=30))
    assert trader.done == {} and not (tmp_path / "out" / live.CHECKPOINTS).exists()


def test_an_error_at_one_break_is_logged_and_the_card_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.5)
    trader = _trader(tmp_path, [_page(1)], monkeypatch)

    def broken(models: object, fight: object, rounds: object) -> pl.DataFrame:
        raise ValueError("model failed")

    monkeypatch.setattr(live, "chances", broken)
    trader.step(BELL + timedelta(seconds=30))  # does not raise
    (checkpoint,) = live.read_lines(tmp_path / "out" / live.CHECKPOINTS)
    assert checkpoint["status"] == "error" and "model failed" in checkpoint["error"]


def test_a_price_from_both_fighters_markets() -> None:
    trades = pl.DataFrame(
        {"ticker": ["A", "B"], "yes_price_e4": [6000, 3000], "count_e2": [100, 300]}
    )
    assert live.price_of_a(trades, "B") == pytest.approx((0.6 * 1 + 0.7 * 3) / 4)
    assert live.price_of_a(trades.clear(), "B") is None


def test_the_model_is_not_run_without_a_pre_fight_price_or_a_round() -> None:
    frame = live.fight_frame("f1", date(2026, 10, 17), 3, None, None)
    rounds = live.round_rows(_page(1), "f1", a_id=1)
    assert live.chances(None, frame, rounds).height == 0  # type: ignore[arg-type]
    priced = live.fight_frame("f1", date(2026, 10, 17), 3, 0.5, None)
    assert live.chances(None, priced, rounds.clear()).height == 0  # type: ignore[arg-type]


def test_the_live_fight_brings_its_weight_class_to_the_model() -> None:
    frame = live.fight_frame("f1", date(2026, 10, 17), 3, 0.5, "Heavyweight")
    rounds = live.round_rows(_page(1), "f1", a_id=1)
    assert build_checkpoints(frame, rounds)["weight_class"].to_list() == ["Heavyweight"]


def test_a_budget_caps_what_the_card_spends_fees_included() -> None:
    chance = {"decision_a": 0.9, "decision_b": 0.9, "p_distance": 0.9}
    offered: list[dict[str, Any]] = [
        {"fight_id": "f1", "rule": "decision", "ticker": t, "side": "yes", "fighter": f, "k": None}
        for t, f in (("A", "a"), ("B", "b"))
    ]
    deep = {"orderbook_fp": {"no_dollars": [["0.50", "10000"]]}}  # yes asks at 0.50
    rows = live.decide(chance, 1, offered, {"A": deep, "B": deep}, cap=50.0, budget=60.0)
    spent = [row["paid"] + row["fee"] for row in rows]
    assert spent[0] <= 50.0 + 3.5 and sum(spent) <= 60.0  # the second buy gets what is left
    assert rows[1]["contracts"] > 0 and rows[1]["budget_left"] == pytest.approx(60.0 - spent[0])
    none_left = live.decide(chance, 1, offered, {"A": deep, "B": deep}, cap=50.0, budget=0.1)
    assert all(row["contracts"] == 0 for row in none_left)


def test_a_restarted_trader_remembers_what_it_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.5)
    trader = _trader(tmp_path, [_page(1)], monkeypatch)
    trader.budget = 1000.0
    trader.step(BELL + timedelta(seconds=30))
    spent = trader.spent
    assert 0 < spent <= 500.0 * 1.08
    again = _trader(tmp_path, [], monkeypatch)
    assert again.spent == pytest.approx(spent)


def test_the_main_card_keeps_its_reserve(tmp_path: Path) -> None:
    fights = pl.DataFrame(
        {"fight_id": ["p1", "m1"], "segment": ["Prelims1", "Main"]},
    )
    offered = pl.DataFrame({"fight_id": ["p1", "m1"]})
    trader = live.Trader(
        live.Recording(tmp_path / "rec"), fights, pl.DataFrame(), offered,
        None, None, tmp_path / "out", budget=1000.0, reserve_main=400.0,  # type: ignore[arg-type]
        log=lambda _: None,
    )  # fmt: skip
    trader.spent_by_fight = {"p1": 590.0}
    trader.spent = 590.0
    assert trader.allowance("p1") == pytest.approx(10.0)  # the prelims share $600
    assert trader.allowance("m1") == pytest.approx(410.0)  # the main card gets the rest
    trader.spent_by_fight = {"p1": 100.0, "m1": 800.0}
    trader.spent = 900.0
    assert trader.allowance("p1") == pytest.approx(100.0)  # never more than the budget left


def test_without_a_main_card_nothing_is_held_back(tmp_path: Path) -> None:
    fights = pl.DataFrame({"fight_id": ["p1"], "segment": ["Prelims1"]})
    offered = pl.DataFrame({"fight_id": ["p1"]})
    trader = live.Trader(
        live.Recording(tmp_path / "rec"), fights, pl.DataFrame(), offered,
        None, None, tmp_path / "out", budget=1000.0, reserve_main=400.0,  # type: ignore[arg-type]
        log=lambda _: None,
    )  # fmt: skip
    assert trader.reserve_main == 0.0 and trader.allowance("p1") == pytest.approx(1000.0)


def _seen(clinch_s: float, ground_s: float, late_ground_s: float | None = 0.0) -> dict[str, Any]:
    return {"round": 1, "distance_s": 300.0 - clinch_s - ground_s, "clinch_s": clinch_s,
            "ground_s": ground_s, "late_ground_s": late_ground_s}  # fmt: skip


@pytest.mark.parametrize(
    ("seen", "bought", "why"),
    [
        (_seen(70.0, 50.0), True, "video agrees"),  # within 35 s of the feed's 60 and 60
        (_seen(130.0, 60.0), False, "video and feed disagree"),  # 70 s more clinch
        (_seen(60.0, 60.0, late_ground_s=45.0), False, "round ended on the ground"),
    ],
)
def test_with_vision_a_buy_goes_ahead_only_where_the_video_agrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any], bought: bool, why: str
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    trader = _trader(tmp_path, [_page(1)], monkeypatch, vision=lambda fight, number: seen)
    trader.step(BELL + timedelta(seconds=30))
    (order,) = live.read_lines(tmp_path / "out" / live.ORDERS)
    assert (order["contracts"] > 0) is bought and order.get("blocked", "video agrees") == why
    (checkpoint,) = live.read_lines(tmp_path / "out" / live.CHECKPOINTS)
    assert checkpoint["vision"]["why"] == why and checkpoint["vision"]["allows"] is bought


def test_with_vision_the_trader_waits_for_the_video_then_holds_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    answers: list[dict[str, Any] | None] = [None, _seen(60.0, 60.0)]
    trader = _trader(
        tmp_path, [_page(1)] * 3, monkeypatch, vision=lambda fight, number: answers.pop(0)
    )
    trader.step(BELL + timedelta(seconds=30))  # the stream has not shown the round's end yet
    assert not (tmp_path / "out" / live.ORDERS).exists()
    trader.step(BELL + timedelta(seconds=33))
    (order,) = live.read_lines(tmp_path / "out" / live.ORDERS)
    assert order["contracts"] > 0
    # With no video by the deadline, nothing is bought and the reason is kept.
    late = _trader(tmp_path / "late", [_page(1)] * 60, monkeypatch, vision=lambda f, n: None)
    for seconds in range(30, 90):
        late.step(BELL + timedelta(seconds=seconds))
    (order,) = live.read_lines(tmp_path / "late" / "out" / live.ORDERS)
    assert order["contracts"] == 0 and order["blocked"] == "no video"


def test_a_settle_read_is_due_once_its_offset_has_passed() -> None:
    assert live.due_reads(46.0, frozenset({10, 20}), (10, 20, 45, 60, 90)) == [45]
    assert live.due_reads(9.9, frozenset(), (10, 20)) == []
    assert live.due_reads(25.0, frozenset(), (20, 10)) == [10, 20]


def _settle_run(
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    offsets: tuple[int, ...],
    page: dict[str, object] | None = None,
) -> None:
    """One break of one fight, stepped second by second to 100 s after the bell."""
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    trader = _trader(folder, [page or _page(1)] * 400, monkeypatch)
    trader.settle_offsets = offsets
    for seconds in range(101):
        trader.step(BELL + timedelta(seconds=seconds))


def test_the_settle_log_has_one_row_for_each_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _settle_run(tmp_path, monkeypatch, (10, 20, 45, 60, 90))
    rows = live.read_lines(tmp_path / "out" / live.READS)
    assert [row["offset_s"] for row in rows] == [10, 20, 45, 60, 90]
    assert {(row["fight_id"], row["after_round"]) for row in rows} == {("13300", 1)}
    assert rows[2]["read_ts"] == (BELL + timedelta(seconds=45)).isoformat()
    (checkpoint,) = live.read_lines(tmp_path / "out" / live.CHECKPOINTS)
    assert rows[2]["statistics"] == checkpoint["statistics"]  # written as the checkpoint's are


def test_without_offsets_there_is_no_settle_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _settle_run(tmp_path, monkeypatch, ())
    assert not (tmp_path / "out" / live.READS).exists()


def test_a_fight_that_ended_in_the_round_has_no_settle_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _settle_run(tmp_path, monkeypatch, (10, 20), {**_page(1), "Result": {"Method": "KO/TKO"}})
    assert not (tmp_path / "out" / live.READS).exists()


def test_the_settle_log_changes_no_checkpoint_and_no_buy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _settle_run(tmp_path / "with", monkeypatch, (10, 20, 45, 60, 90))
    _settle_run(tmp_path / "without", monkeypatch, ())
    for name in (live.CHECKPOINTS, live.ORDERS):
        logged = (tmp_path / "with" / "out" / name).read_text()
        assert logged and logged == (tmp_path / "without" / "out" / name).read_text()


class _Fixed:
    """An in-round model giving red the same chance at every moment; it keeps what it was shown."""

    def __init__(self, p: float) -> None:
        self.p = p
        self.shown: list[pl.DataFrame] = []

    def predict(self, rows: pl.DataFrame) -> Any:
        self.shown.append(rows)
        return [self.p] * rows.height


def _knockdown_trader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inround: Any,
    *,
    number: int = 1,
    ended: bool = False,
) -> live.Trader:
    """A trader on one fight in which red (id 1) knocks blue down 60 s into round `number`,
    after a takedown by blue; every entry is seen 11 s after its timestamp."""
    trader = _trader(tmp_path, [_page(number - 1)], monkeypatch, rounds=max(number - 1, 1))
    start = BELL + timedelta(minutes=1) if number > 1 else BELL - timedelta(minutes=5)
    entries = [
        ("round_start", start, "5:00", None),
        ("takedown", start + timedelta(seconds=30), "4:30", 2),
        ("knockdown", start + timedelta(seconds=60), "4:00", 1),
    ]
    if ended:
        entries.append(("round_end", start + timedelta(seconds=62), "3:58", None))
    with (tmp_path / "rec" / "changes.jsonl").open("a") as handle:
        for index, (kind, moment, left, fighter) in enumerate(entries, 100):
            action = {"ActionId": index, "Type": kind, "RoundNumber": number, "RoundTime": left,
                      "Timestamp": moment.isoformat(), "FighterId": fighter}  # fmt: skip
            row = {"seen_ts": (moment + timedelta(seconds=11)).isoformat(), "change": "added",
                   "fight_id": 13300, "key": str(index), "action": action}  # fmt: skip
            handle.write(json.dumps(row) + "\n")
    asks = {"A": "0.50", "B": "0.40"}  # yes asks: red at 0.50, blue at 0.40

    def book(ticker: str) -> dict[str, Any]:
        price = asks.get(ticker, "0.50")
        return {"orderbook_fp": {"no_dollars": [[f"{1 - float(price):.2f}", "1000"]]}}

    trader.sources = live.Sources(trader.sources.fight, book, trader.sources.trades)
    trader.inround = inround
    return trader


def test_a_knockdown_buys_the_side_the_in_round_model_puts_a_margin_above_the_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    model = _Fixed(0.75)
    trader = _knockdown_trader(tmp_path, monkeypatch, model)
    knockdown = BELL - timedelta(minutes=4)
    trader.step(knockdown + timedelta(seconds=10))
    assert not (tmp_path / "out" / live.KNOCKDOWNS).exists()  # not seen yet
    trader.step(knockdown + timedelta(seconds=11))
    (shown,) = model.shown
    row = shown.row(0, named=True)
    assert (row["kd_a"], row["kd_b"], row["td_a"], row["td_b"]) == (1, 0, 0, 1)
    assert (row["since_kd_a"], row["since_kd_b"]) == (11.0, 300.0)
    assert (row["round"], row["elapsed_s"], row["scheduled_rounds"]) == (1, 71.0, 3)
    assert row["z_before"] == pytest.approx(math.log(0.55 / 0.45))  # the pre-fight price
    orders = live.read_lines(tmp_path / "out" / live.ORDERS)
    bought = {order["ticker"]: order for order in orders if order["rule"] == "knockdown"}
    assert bought["A"]["contracts"] > 0 and bought["A"]["limit"] == pytest.approx(0.65)
    assert bought["B"]["contracts"] == 0  # blue at 0.25 is not above its ask of 0.40
    assert bought["A"]["paid"] == pytest.approx(500.0, abs=0.5)  # the cap, as for every rule
    (looked,) = live.read_lines(tmp_path / "out" / live.KNOCKDOWNS)
    assert looked["status"] == "traded" and looked["model"] == pytest.approx(0.75)
    trader.step(knockdown + timedelta(seconds=40))
    assert len(live.read_lines(tmp_path / "out" / live.KNOCKDOWNS)) == 1  # once per knockdown
    again = _trader(tmp_path, [], monkeypatch)  # a restart does not act on it again
    assert again.knocked == {("13300", "102")}


def test_a_knockdown_later_in_the_fight_starts_from_the_last_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    monkeypatch.setattr(live, "stacked", lambda models, fight, rounds: 0.7)
    model = _Fixed(0.5)
    trader = _knockdown_trader(tmp_path, monkeypatch, model, number=2)
    trader.step(BELL + timedelta(minutes=2, seconds=11))
    (shown,) = model.shown
    assert shown["z_before"][0] == pytest.approx(math.log(0.7 / 0.3))
    assert shown["round"][0] == 2


def test_a_knockdown_seen_after_its_round_ended_is_not_acted_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    model = _Fixed(0.75)
    trader = _knockdown_trader(tmp_path, monkeypatch, model, ended=True)
    trader.step(BELL - timedelta(minutes=4) + timedelta(seconds=13))  # the end is seen too
    (looked,) = live.read_lines(tmp_path / "out" / live.KNOCKDOWNS)
    assert looked["status"] == "round over" and model.shown == []
    assert not [
        o for o in live.read_lines(tmp_path / "out" / live.ORDERS) if o["rule"] == "knockdown"
    ]


def test_without_the_in_round_model_a_knockdown_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    trader = _knockdown_trader(tmp_path, monkeypatch, None)
    for seconds in range(0, 120):
        trader.step(BELL - timedelta(minutes=4) + timedelta(seconds=seconds))
    assert not (tmp_path / "out" / live.KNOCKDOWNS).exists()
    assert not (tmp_path / "out" / live.ORDERS).exists()


def test_a_knockdown_order_settles_on_the_winner_market() -> None:
    contract = {"fight_id": "f1", "rule": "knockdown", "ticker": "A", "side": "yes",
                "fighter": "b", "k": None}  # fmt: skip
    assert live.model_for(contract, {"win_a": 0.7, "win_b": 0.3}) == pytest.approx(0.3)


FIRST_BREAK = BELL - timedelta(minutes=6) + timedelta(seconds=30)  # round 1's, in a 2-round trader


def _winner_trader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    readings: dict[int, float],
    *,
    winner_budget: float | None = 1000.0,
) -> live.Trader:
    """A trader on one fight whose rounds 1 and 2 ended six minutes apart, with the winner rule
    on (`winner_budget`): the stacked model gives red `readings[n]` after round n. Red's winner
    market (A) has yes asks and bids at 0.50, blue's (B) asks at 0.65 and bids at 0.20, 1,000
    contracts each; the distance contract's asks are at 0.50."""
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    trader = _trader(tmp_path, [_page(1), _page(2)], monkeypatch, rounds=2)

    def model(models: object, fight: object, rounds: pl.DataFrame) -> pl.DataFrame:
        return pl.DataFrame(
            {"fight_id": ["13300"], "after_round": [rounds["round"].max()], "p_sim": [0.6],
             "p_distance": [0.7], "p_decision": [0.5], "decision_a": [0.35],
             "decision_b": [0.35], "ends_before_3": [0.3]}
        )  # fmt: skip

    monkeypatch.setattr(live, "chances", model)
    monkeypatch.setattr(
        live, "stacked", lambda models, fight, rounds: readings[rounds["round"].max()]
    )
    quotes = {"A": ("0.50", "0.50"), "B": ("0.65", "0.20")}  # yes ask, yes bid

    def book(ticker: str) -> dict[str, Any]:
        ask, bid = quotes.get(ticker, ("0.50", None))
        found: dict[str, Any] = {"no_dollars": [[f"{1 - float(ask):.2f}", "1000"]]}
        return {"orderbook_fp": found | ({"yes_dollars": [[bid, "1000"]]} if bid else {})}

    trader.sources = live.Sources(trader.sources.fight, book, trader.sources.trades)
    trader.winner_budget = winner_budget
    trader.__post_init__()
    return trader


def _winner_orders(tmp_path: Path) -> list[dict[str, Any]]:
    return [o for o in live.read_lines(tmp_path / "out" / live.ORDERS) if o["rule"] == "winner"]


@pytest.mark.parametrize(
    ("red", "bought"),
    [(0.60, {"A"}), (0.59, set()), (0.25, {"B"}), (0.26, set())],
)
def test_the_winner_rule_buys_a_fighter_the_model_puts_the_gap_above_the_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, red: float, bought: set[str]
) -> None:
    trader = _winner_trader(tmp_path, monkeypatch, {1: red})
    trader.step(FIRST_BREAK)
    orders = _winner_orders(tmp_path)
    assert {o["ticker"] for o in orders} == {"A", "B"} and {o["side"] for o in orders} == {"yes"}
    assert {o["ticker"] for o in orders if o["contracts"] > 0} == bought  # at the gap, not below
    assert {o["after_round"] for o in orders} == {1}
    for order in (o for o in orders if o["contracts"] > 0):
        assert order["paid"] == pytest.approx(500.0, abs=0.5)  # the cap, as for every rule
        assert trader.winner_spent == pytest.approx(order["paid"] + order["fee"])


@pytest.mark.parametrize(("red", "sold"), [(0.40, 1000.0), (0.41, 0.0)])
def test_the_winner_rule_sells_what_it_holds_where_the_bid_is_the_gap_above_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, red: float, sold: float
) -> None:
    trader = _winner_trader(tmp_path, monkeypatch, {1: 0.62, 2: red})
    trader.step(FIRST_BREAK)  # red at 0.62: buys 1,000 of red's at 0.50
    (buy,) = [o for o in _winner_orders(tmp_path) if o["contracts"] > 0]
    assert (buy["ticker"], buy["contracts"]) == ("A", pytest.approx(1000.0))
    pot = trader.winner_spent
    trader.step(BELL + timedelta(seconds=30))  # red falls to `red`; its best bid is still 0.50
    (sell,) = [o for o in _winner_orders(tmp_path) if o["side"] == "no"]
    assert (sell["ticker"], sell["fighter"], sell["after_round"]) == ("A", "a", 2)
    assert sell["contracts"] == pytest.approx(sold)  # every contract held, or none
    assert sell["paid"] == pytest.approx(sold * 0.50)  # a no at 1 - 0.50, which Kalshi nets
    assert trader.winner_spent == pytest.approx(pot)  # a sell is not charged to the pot
    again = _winner_trader(tmp_path, monkeypatch, {})  # a restart counts what is still held
    assert again.held_e2 == {"A": round((1000.0 - sold) * 100)}
    assert again.winner_spent == pytest.approx(pot) and again.spent == pytest.approx(trader.spent)


def test_a_sell_and_its_buy_settle_to_the_difference_in_price_less_fees() -> None:
    from fightprob.paper.settle import ORDER_SCHEMA, settle, summary

    held = {"fight_id": "f1", "rule": "winner", "ticker": "A", "fighter": "a", "k": None,
            "contracts": 100.0, "best_size": 100.0, "budget_left": None}  # fmt: skip
    buy = {**held, "side": "yes", "after_round": 1, "model": 0.62, "limit": 0.52,
           "best_ask": 0.40, "paid": 40.0, "fee": 1.68}  # fmt: skip
    # Sold into a bid of 0.55: a no at 0.45.
    sell = {**held, "side": "no", "after_round": 2, "model": 0.65, "limit": 0.55,
            "best_ask": 0.45, "paid": 45.0, "fee": 1.74}  # fmt: skip
    orders = pl.DataFrame([buy, sell], schema=ORDER_SCHEMA)
    for result in ("yes", "no"):
        settled = settle(orders, pl.DataFrame({"ticker": ["A"], "result": [result]}))
        assert settled["pnl"].sum() == pytest.approx(100 * (0.55 - 0.40) - 1.68 - 1.74)
    row = summary(settled).filter(pl.col("rule") == "winner").row(0, named=True)
    assert (row["buys"], row["paid"]) == (1, 40.0)  # the sell's no is neither a buy nor money paid
    assert row["fees"] == pytest.approx(1.68 + 1.74)


def test_the_winner_rule_spends_its_own_pot_and_never_the_card_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trader = _winner_trader(tmp_path, monkeypatch, {1: 0.62}, winner_budget=30.0)
    trader.budget = 10.0  # the card's pot, which the distance rule's buy spends
    trader.step(FIRST_BREAK)
    cost = {
        o["rule"]: o["paid"] + o["fee"]
        for o in live.read_lines(tmp_path / "out" / live.ORDERS)
        if o["contracts"] > 0
    }
    assert set(cost) == {"distance", "winner"}
    assert cost["distance"] <= 10.0 and trader.spent == pytest.approx(cost["distance"])
    assert 10.0 < cost["winner"] <= 30.0 and trader.winner_spent == pytest.approx(cost["winner"])


def test_the_winner_pot_holds_back_the_main_card_s_share(tmp_path: Path) -> None:
    fights = pl.DataFrame({"fight_id": ["p1", "m1"], "segment": ["Prelims1", "Main"]})
    both = pl.DataFrame({"fight_id": ["p1", "m1"]})
    trader = live.Trader(
        live.Recording(tmp_path / "rec"), fights, both, both, None, None,  # type: ignore[arg-type]
        tmp_path / "out", budget=1000.0, reserve_main=400.0, winner_budget=500.0,
        log=lambda _: None,
    )  # fmt: skip
    trader.winner_by_fight = {"p1": 290.0}
    trader.winner_spent = 290.0
    assert trader.winner_allowance("p1") == pytest.approx(10.0)  # 40% of $500 kept back
    assert trader.winner_allowance("m1") == pytest.approx(210.0)
    assert trader.allowance("p1") == pytest.approx(600.0)  # the card's pot is untouched


def test_without_the_winner_option_the_trader_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on = _winner_trader(tmp_path / "on", monkeypatch, {1: 0.62, 2: 0.40})
    on.step(FIRST_BREAK)
    on.step(BELL + timedelta(seconds=30))
    off = _winner_trader(tmp_path / "off", monkeypatch, {}, winner_budget=None)  # never read
    off.step(FIRST_BREAK)
    off.step(BELL + timedelta(seconds=30))
    lines = {
        name: (tmp_path / name / "out" / live.ORDERS).read_text().splitlines()
        for name in ("on", "off")
    }
    assert lines["off"] == [line for line in lines["on"] if '"rule":"winner"' not in line]
    assert len(lines["on"]) > len(lines["off"]) == 2  # the distance rule's two breaks
    checkpoints = [(tmp_path / n / "out" / live.CHECKPOINTS).read_text() for n in ("on", "off")]
    assert checkpoints[0] == checkpoints[1]
    assert off.winner_spent == 0.0 and off.held_e2 == {}


def _winner_contract(side: str) -> dict[str, object]:
    return {
        "fight_id": "1",
        "rule": "winner",
        "ticker": "W",
        "side": side,
        "fighter": "a",
        "k": None,
    }


def test_a_buy_under_the_floor_is_skipped_and_marked() -> None:
    book = {
        "W": {"orderbook_fp": {"no_dollars": [["0.99", "1000"], ["0.80", "1000"]]}}
    }  # asks 0.01, 0.20
    (order,) = live.decide({"win_a": 0.40}, 1, [_winner_contract("yes")], book, cap=5.0)
    assert order["contracts"] == 0 and order["paid"] == 0
    assert order["best_ask"] == 0.01 and order["skipped"] == "below floor"


def test_a_buy_at_the_floor_goes_ahead() -> None:
    book = {"W": {"orderbook_fp": {"no_dollars": [["0.95", "1000"]]}}}  # ask 0.05
    (order,) = live.decide({"win_a": 0.40}, 1, [_winner_contract("yes")], book, cap=5.0)
    assert order["contracts"] == pytest.approx(100.0) and "skipped" not in order


def test_the_winner_rules_sell_is_not_held_back_by_the_floor() -> None:
    book = {"W": {"orderbook_fp": {"yes_dollars": [["0.97", "1000"]]}}}  # no asks at 0.03
    (order,) = live.decide({"win_a": 0.80}, 1, [_winner_contract("no")], book, cap=5.0)
    assert order["contracts"] > 0 and "skipped" not in order


def test_a_floor_of_zero_buys_the_cheap_ask_as_before() -> None:
    book = {"W": {"orderbook_fp": {"no_dollars": [["0.99", "1000"]]}}}  # ask 0.01
    (order,) = live.decide({"win_a": 0.40}, 1, [_winner_contract("yes")], book, cap=5.0, floor=0.0)
    assert order["contracts"] == pytest.approx(500.0)


@pytest.mark.parametrize(
    ("after_round", "details", "behind"),
    [
        (1, None, False),  # no live data: no check
        (1, {"status": "live", "current_round": 1}, False),  # still in the break
        (1, {"status": "live", "current_round": 2}, False),  # the next round, just begun
        (1, {"status": "live", "current_round": 3}, True),  # a whole round later
        (2, {"status": "closed", "current_round": 2}, True),  # already over
        (2, {"widget_status": "finished"}, True),
    ],
)
def test_the_feed_is_behind_when_the_live_clock_is_a_round_ahead_or_over(
    after_round: int, details: dict[str, Any] | None, behind: bool
) -> None:
    assert (live.feed_behind(after_round, details) is not None) is behind


def test_a_break_the_live_clock_has_passed_is_logged_but_not_bought(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live.Trader, "_prior", lambda self, fight_id, first_bell: 0.55)
    trader = _trader(tmp_path, [_page(1)], monkeypatch)
    over = {"status": "closed", "current_round": 2}
    trader.sources = live.Sources(
        trader.sources.fight, trader.sources.book, trader.sources.trades, clock=lambda _: over
    )
    trader.step(BELL + timedelta(seconds=30))
    (order,) = live.read_lines(tmp_path / "out" / live.ORDERS)
    assert order["contracts"] == 0 and order["blocked"].startswith("feed behind")
    (checkpoint,) = live.read_lines(tmp_path / "out" / live.CHECKPOINTS)
    assert checkpoint["clock"] == over
