from datetime import UTC, date, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from fightprob.cli import main
from fightprob.feed.delays import report
from fightprob.feed.watch import (
    CHANGES,
    LATEST,
    POLLS,
    USER_AGENT,
    candidate_ids,
    feed_client,
    find_event,
    folder_for,
    interval_for,
    read_jsonl,
    watch,
)
from fightprob.markets.tape import EVENT_SCHEMA, MARKET_SCHEMA, TRADE_SCHEMA

Json = dict[str, Any]
Answer = Json | int | Exception

START = datetime(2026, 10, 17, 22, 0, tzinfo=UTC)  # round 1's bell
RED, BLUE = 111, 222


class Clock:
    """Wall and monotonic time that move only when slept, or while a request is answered."""

    def __init__(self, at: datetime) -> None:
        self.base, self.t = at, 0.0
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self.base + timedelta(seconds=self.t)

    def monotonic(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


def _stamp(at: datetime) -> str:
    return at.strftime("%Y-%m-%dT%H:%M:%SZ")


def _entry(
    action_id: int, kind: str, left: str, seconds: float, fighter: int | None = None
) -> Json:
    return {"ActionId": action_id, "FighterId": fighter, "Type": kind, "RoundNumber": 1,
            "RoundTime": left, "Timestamp": _stamp(START + timedelta(seconds=seconds))}  # fmt: skip


def _fighter(fighter_id: int, first: str, last: str, corner: str) -> Json:
    return {"FighterId": fighter_id, "Name": {"FirstName": first, "LastName": last},
            "Corner": corner}  # fmt: skip


def _event(log: list[Json], status: str = "Live", starts: datetime = START) -> Json:
    due = _stamp(starts - timedelta(minutes=30))
    fight = {
        "FightId": 13300,
        "Status": status,
        "CardSegmentStartTime": due,
        "Fighters": [_fighter(BLUE, "Bob", "Blue", "Blue"), _fighter(RED, "Ron", "Red", "Red")],
        "FightNightTracking": log,
    }
    return {"LiveEventDetail": {"EventId": 1350, "Name": "UFC Test", "StartTime": due,
                                "TimeZone": "GMT-07:00", "Status": status, "LiveFightId": 13300,
                                "LiveRoundNumber": 1, "LiveRoundElapsedTime": None,
                                "FightCard": [fight]}}  # fmt: skip


def _client(clock: Clock, answers: list[Answer], requests: list[httpx.Request]) -> httpx.Client:
    script = iter(answers)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        clock.t += 0.1  # each request takes a tenth of a second
        answer = next(script)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, text="<Error>AccessDenied</Error>")
        served = format_datetime(clock.now().replace(microsecond=0), usegmt=True)
        return httpx.Response(200, json=answer, headers={"Date": served, "Age": "0"})

    return feed_client(httpx.MockTransport(handler))


def _watch(clock: Clock, client: httpx.Client, folder: Path) -> Any:
    return watch(client, 1350, folder, now=clock.now, monotonic=clock.monotonic,
                 sleep=clock.sleep, log=lambda _: None)  # fmt: skip


# The round starts at START and is stopped from 0:10 to 0:40 of the clock. The knockdown
# at 4:30 left is corrected to 4:29 a read later, so it happened at START + 31 + 30 s.
ROUND = _entry(1, "round_start", "5:00", 0)
PAUSE = _entry(2, "round_pause", "4:50", 10)
UNPAUSE = _entry(3, "round_unpause", "4:50", 40)
KNOCKDOWN = _entry(4, "knockdown", "4:30", 60, fighter=RED)
CORRECTED = KNOCKDOWN | {"RoundTime": "4:29", "Timestamp": _stamp(START + timedelta(seconds=61))}
TAKEDOWN = _entry(5, "takedown", "4:45", 45, fighter=BLUE)  # 15 s gone, after the stoppage
WITHDRAWN = _entry(6, "takedown_attempt", "4:40", 50, fighter=BLUE)

SCRIPT: list[Answer] = [
    _event([ROUND, PAUSE, UNPAUSE]),  # read at START + 60.1 s: already there, times unknown
    _event([ROUND, PAUSE, UNPAUSE]),  # + 62.1
    _event([ROUND, PAUSE, UNPAUSE, KNOCKDOWN]),  # + 64.1: the knockdown appears
    _event([ROUND, PAUSE, UNPAUSE, CORRECTED, TAKEDOWN, WITHDRAWN]),  # + 66.1
    _event([ROUND, PAUSE, UNPAUSE, CORRECTED, TAKEDOWN]),  # + 68.1: the attempt is withdrawn
    _event([ROUND, PAUSE, UNPAUSE, CORRECTED, TAKEDOWN], status="Final"),
]


def _record(tmp_path: Path) -> Path:
    clock, requests = Clock(START + timedelta(seconds=60)), list[httpx.Request]()
    folder = tmp_path / "feed" / "2026-10-17" / "event-1350"
    summary = _watch(clock, _client(clock, SCRIPT, requests), folder)
    assert (summary.polls, summary.knockdowns, summary.stopped) == (6, 1, "the card is final")
    assert not summary.gave_up
    assert {r.headers["user-agent"] for r in requests} == {USER_AGENT}
    assert {r.url.path for r in requests} == {"/api/v3/event/live/1350.json"}
    assert clock.sleeps == pytest.approx([1.9] * 5)  # one read every two seconds
    return folder


def test_watch_records_when_each_entry_first_appears(tmp_path: Path) -> None:
    folder = _record(tmp_path)
    changes = read_jsonl(folder / CHANGES)
    assert [(c["poll"], c["change"], c["action_id"]) for c in changes] == [
        (0, "added", 1), (0, "added", 2), (0, "added", 3),
        (2, "added", 4),
        (3, "changed", 4), (3, "added", 5), (3, "added", 6),
        (4, "removed", 6),
    ]  # fmt: skip
    assert changes[0]["previous_poll_ts"] is None  # nothing to say when these were posted
    knockdown = changes[3]
    assert knockdown["seen_ts"] == (START + timedelta(seconds=64.1)).isoformat()
    assert knockdown["previous_poll_ts"] == (START + timedelta(seconds=62.1)).isoformat()
    assert (knockdown["type"], knockdown["round_time"], knockdown["fighter_id"]) == (
        "knockdown", "4:30", RED,
    )  # fmt: skip

    polls = read_jsonl(folder / POLLS)
    assert [p["changes"] for p in polls] == [3, 0, 1, 3, 1, 0]
    assert polls[-1]["event_status"] == "Final"
    assert polls[0]["headers"]["age"] == "0"
    assert (folder / LATEST).exists()


def test_watch_stops_when_the_feed_refuses(tmp_path: Path) -> None:
    clock, requests = Clock(START), list[httpx.Request]()
    summary = _watch(clock, _client(clock, [403], requests), tmp_path / "event")
    assert len(requests) == 1 and summary.gave_up
    assert summary.stopped == "the feed refused (HTTP 403)"
    assert clock.sleeps == []
    assert read_jsonl(tmp_path / "event" / POLLS)[0]["error"] == "HTTP 403"


def test_watch_backs_off_through_failed_reads_and_carries_on(tmp_path: Path) -> None:
    clock, requests, said = Clock(START), list[httpx.Request](), list[str]()
    answers: list[Answer] = [
        httpx.ConnectError("no route"), 503, 502, 502, 502,  # five failed reads in a row
        _event([ROUND]),  # the feed is back
        502,  # one more: the wait starts again from 4 s
        _event([ROUND], status="Final"),
    ]  # fmt: skip
    summary = watch(_client(clock, answers, requests), 1350, tmp_path / "event", now=clock.now,
                    monotonic=clock.monotonic, sleep=clock.sleep, log=said.append)  # fmt: skip
    assert len(requests) == 8 and not summary.gave_up
    assert (summary.failed, summary.stopped) == (6, "the card is final")
    # 4, 8 and 16 s between the starts of reads, never more; 2 s again once a read works
    assert clock.sleeps == pytest.approx([3.9, 7.9, 15.9, 15.9, 15.9, 1.9, 3.9])
    assert "read 5 worked again after 5 failed" in said
    polls = read_jsonl(tmp_path / "event" / POLLS)
    assert [p["status"] for p in polls] == [None, 503, 502, 502, 502, 200, 502, 200]


def test_a_second_run_carries_on_from_the_first(tmp_path: Path) -> None:
    folder = tmp_path / "event"
    clock = Clock(START + timedelta(seconds=60))
    _watch(clock, _client(clock, [_event([ROUND]), 403], []), folder)
    first_read = read_jsonl(folder / POLLS)[0]["received_ts"]

    clock.t += 30  # restarted half a minute later
    answers: list[Answer] = [_event([ROUND, KNOCKDOWN]), _event([ROUND, KNOCKDOWN], "Final")]
    _watch(clock, _client(clock, answers, []), folder)
    added = [c for c in read_jsonl(folder / CHANGES) if c["poll"] >= 2]
    assert [(c["change"], c["action_id"]) for c in added] == [("added", 4)]  # not the round
    assert added[0]["previous_poll_ts"] == first_read  # the gap is on record
    assert [p["poll"] for p in read_jsonl(folder / POLLS)] == [0, 1, 2, 3]


def test_reads_slowly_until_shortly_before_the_card() -> None:
    event = _event([], starts=START)["LiveEventDetail"]  # due at START - 30 min
    due = START - timedelta(minutes=30)
    assert interval_for(event, due - timedelta(hours=2), 2.0, 60.0) == 60.0
    assert interval_for(event, due - timedelta(minutes=15, seconds=30), 2.0, 60.0) == 30.0
    assert interval_for(event, due - timedelta(minutes=10), 2.0, 60.0) == 2.0
    assert interval_for({}, due, 2.0, 60.0) == 2.0


def test_finds_the_unfinished_card_nearest_now(tmp_path: Path) -> None:
    now = datetime(2026, 10, 17, 18, 0, tzinfo=UTC)
    events: dict[int, Answer] = {
        1349: 403,  # no such event
        1350: _event([], "Upcoming", now + timedelta(hours=3)),
        1351: _event([], "Final", now),
        1352: _event([], "Upcoming", now + timedelta(days=5)),  # not tonight
        1353: _event([], "Upcoming", now + timedelta(hours=7)),
    }
    clock, requests = Clock(now), list[httpx.Request]()
    client = _client(clock, list(events.values()), requests)
    found = find_event(client, events, now=clock.now, sleep=clock.sleep, log=lambda _: None)
    assert found is not None and found[0] == 1350
    assert len(requests) == 5 and clock.sleeps == [2.0] * 4

    # A server error is tried once more; an id that fails twice is skipped and named.
    tonight = _event([], "Upcoming", now + timedelta(hours=3))
    clock, requests, said = Clock(now), list[httpx.Request](), list[str]()
    client = _client(clock, [503, 502, 502, tonight], requests)
    found = find_event(client, [1360, 1350], now=clock.now, sleep=clock.sleep, log=said.append)
    assert found is not None and found[0] == 1350
    assert len(requests) == 4 and clock.sleeps == [4.0, 2.0, 4.0]
    assert said[-1] == "events [1360] could not be read; if tonight's card is one, pass --event"

    # A rate limit ends the search.
    clock, requests = Clock(now), list[httpx.Request]()
    client = _client(clock, [429], requests)
    assert find_event(client, [1360, 1350], now=clock.now, sleep=clock.sleep,
                      log=lambda _: None) is None  # fmt: skip
    assert len(requests) == 1


def test_candidates_are_unsaved_ids_near_the_newest_crawled(tmp_path: Path) -> None:
    for event_id in (1340, 1342):
        (tmp_path / f"{event_id}.json.gz").touch()
    assert candidate_ids(tmp_path, spread=3) == [1339, 1341, 1343, 1344, 1345]
    assert candidate_ids(tmp_path / "missing") == []


def test_a_restart_after_midnight_uses_the_same_folder(tmp_path: Path) -> None:
    earlier = tmp_path / "2026-10-17" / "event-1350"
    earlier.mkdir(parents=True)
    assert folder_for(tmp_path, 1350, date(2026, 10, 18)) == earlier
    assert folder_for(tmp_path, 1351, date(2026, 10, 18)) == tmp_path / "2026-10-18" / "event-1351"


def _kalshi(root: Path) -> None:
    event = "KXUFCFIGHT-26OCT17BLURED"
    market = {"event_ticker": event, "status": "finalized", "volume_e2": 100}
    markets = pl.DataFrame(
        [market | {"ticker": f"{event}-BLU", "yes_sub_title": "Bob Blue"},
         market | {"ticker": f"{event}-RED", "yes_sub_title": "Ron Red"}],
        schema=MARKET_SCHEMA,
    )  # fmt: skip

    def trade(ticker: str, seconds: float, price_e4: int) -> Json:
        return {"trade_id": f"{ticker}{seconds}", "ticker": f"{event}-{ticker}",
                "created_ts": START + timedelta(seconds=seconds), "yes_price_e4": price_e4,
                "count_e2": 100, "taker_book_side": "bid", "taker_outcome_side": "yes",
                "is_block_trade": False}  # fmt: skip

    trades = pl.DataFrame(
        [trade("RED", 20, 4800), trade("RED", 55, 5000), trade("RED", 62, 5500),
         trade("BLU", 120, 3000)],  # Blue at 30c is Red at 70c
        schema=TRADE_SCHEMA,
    )  # fmt: skip
    listing = {"event_ticker": event, "series_ticker": "KXUFCFIGHT", "title": "Red vs Blue"}
    events = pl.DataFrame([listing], schema=EVENT_SCHEMA)
    for kind, frame in (("markets", markets), ("trades", trades)):
        (root / kind / "KXUFCFIGHT").mkdir(parents=True)
        frame.write_parquet(root / kind / "KXUFCFIGHT" / f"{event}.parquet")
    (root / "events").mkdir()
    events.write_parquet(root / "events" / "KXUFCFIGHT.parquet")


def test_report_times_each_entry_against_the_fight_clock(tmp_path: Path) -> None:
    folder = _record(tmp_path)
    tables = report(folder, tmp_path / "no-kalshi")
    delays = {row["action_id"]: row for row in tables["delays"].iter_rows(named=True)}
    assert sorted(delays) == [1, 2, 4, 5]  # no unpause, and the withdrawn attempt is gone

    knockdown = delays[4]  # 31 s gone on the corrected clock, after a 30 s stoppage
    assert (knockdown["elapsed_s"], knockdown["paused_s"]) == (31, 30.0)
    assert knockdown["clock_ts"] == START + timedelta(seconds=61)
    assert knockdown["delay_s"] == pytest.approx(3.1)  # first read at START + 64.1 s
    assert knockdown["delay_low_s"] == pytest.approx(1.1)  # not there at START + 62.1 s
    assert knockdown["poll_gap_s"] == pytest.approx(2.0)
    assert delays[5]["clock_ts"] == START + timedelta(seconds=45)
    assert delays[5]["delay_s"] == pytest.approx(21.1)
    assert delays[1]["clock_ts"] == START and delays[1]["delay_s"] is None  # there from the start
    assert delays[2]["paused_s"] == 0.0  # the pause itself is not delayed by itself

    summary = {row["type"]: row for row in tables["summary"].iter_rows(named=True)}
    assert set(summary) == {"knockdown", "takedown"}
    assert summary["knockdown"]["within_fast"] == 1.0
    assert summary["takedown"]["within_fast"] == 0.0
    assert tables["reads"]["median_gap_s"] == pytest.approx(2.0)
    assert tables["reads"]["clock_ahead_s"] == pytest.approx(-0.4)  # 0.1 s late, less 0.5
    assert tables["links"].is_empty()
    assert tables["knockdowns"]["live_gain"].to_list() == [None]  # no tape, no prices


def test_report_reads_the_scorers_kalshi_price_around_the_knockdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = _record(tmp_path)
    _kalshi(tmp_path / "kalshi")
    tables = report(folder, tmp_path / "kalshi")
    links = tables["links"].row(0, named=True)
    # Kalshi lists Blue first; the red corner's market is the second.
    assert (links["fight_id"], links["ticker_a"], links["match"]) == (
        13300, "KXUFCFIGHT-26OCT17BLURED-RED", "full_name",
    )  # fmt: skip

    row = tables["knockdowns"].row(0, named=True)
    assert row["clock-30"] == pytest.approx(0.48)
    assert row["clock+0"] == pytest.approx(0.50)
    assert row["clock+5"] == row["seen+0"] == pytest.approx(0.55)
    assert row["clock+65"] == row["seen+60"] == pytest.approx(0.70)  # from Blue's market
    assert row["clock+120"] is None  # the newest trade is over a minute old
    assert row["backtest_gain"] == row["live_gain"] == pytest.approx(0.15)

    code = main(["feed", "report", "--folder", str(folder), "--kalshi", str(tmp_path / "kalshi")])
    assert code == 0
    assert "knockdown" in capsys.readouterr().out
    assert pl.read_parquet(folder / "delays.parquet").height == 4
    assert pl.read_parquet(folder / "knockdown_prices.parquet").height == 9


def test_watch_help_says_running_it_is_the_owners_call(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["feed", "watch", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "terms of use restrict automated access" in text
    assert "the owner's decision" in text
    assert main(["feed", "watch", "--interval", "0.5"]) == 2  # refused before any request
