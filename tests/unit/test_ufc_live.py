from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from fightprob.data.names import pair_key
from fightprob.data.ufc_live import (
    LiveFeed,
    crawl,
    link_to_fights,
    parse_actions,
    parse_live,
    parse_round_times,
)

Json = dict[str, Any]


def _fighter(fighter_id: int, first: str, last: str, corner: str, outcome: str) -> Json:
    return {
        "FighterId": fighter_id,
        "Name": {"FirstName": first, "LastName": last, "NickName": None},
        "Corner": corner,
        "Outcome": {"OutcomeId": 1, "Outcome": outcome},
        "DOB": "1985-03-04",
        "Reach": 70.0,
        "Height": 66.0,
        "Stance": "Orthodox",
    }


def _round_stats(fighter_id: int) -> Json:
    return {
        "FighterId": fighter_id,
        "Rounds": [
            {
                "RoundNumber": 1,
                "Knockdowns": 0,
                "SigStrikesLanded": 10,
                "SigStrikesAttempted": 28,
                "SigStrikesAccuracy": 35.71,
                "ControlTime": "0:05",
                "GroundTime": "1:25",
            }
        ],
    }


def _fight(fight_id: int = 11980) -> Json:
    def round_scores(number: int, red: int | None, blue: int) -> Json:
        fighters = [{"FighterId": 2773, "Score": red}, {"FighterId": 3424, "Score": blue}]
        return {"RoundNumber": number, "Fighters": fighters}

    return {
        "FightId": fight_id,
        "Status": "Final",
        "OfficialStats": True,
        "CardSegmentStartTime": "2025-04-06T01:00Z",
        "Event": {"EventId": 1250, "Name": "UFC Test", "StartTime": "2025-04-05T22:00Z"},
        "Fighters": [
            _fighter(3424, "Lerone", "Murphy", "Blue", "Win"),
            _fighter(2773, "Josh", "Emmett", "Red", "Loss"),
        ],
        "Result": {
            "Method": "Decision - Unanimous",
            "EndingRound": 5,
            "EndingTime": "5:00",
            "RoundScores": [
                {
                    "JudgeId": 230,
                    "JudgeFirstName": "Ben",
                    "JudgeLastName": "Cartlidge",
                    # The second round has no score for the red corner and is skipped.
                    "Rounds": [round_scores(1, 10, 9), round_scores(2, None, 10)],
                }
            ],
        },
        "RuleSet": {"PossibleRounds": 5},
        "RoundStats": [_round_stats(2773), _round_stats(3424)],
    }


def _action(
    kind: str, round_number: int | None, clock: str, fighter: int | None = None, left: str = ""
) -> Json:
    return {"Type": kind, "RoundNumber": round_number, "Timestamp": f"2025-04-06T02:{clock}Z",
            "FighterId": fighter, "RoundTime": left,
            "ActionId": int(clock.replace(":", ""))}  # fmt: skip


TRACKING = [
    _action("walkout", None, "00:00"),
    _action("round_start", 1, "05:00"),
    _action("round_end", 1, "10:01"),
    _action("round_end", 1, "10:20"),  # logged twice: the later one stands
    _action("round_start", 2, "11:12"),
    _action("takedown", 2, "12:00", fighter=7, left="4:12"),
]


def _event(event_id: int, status: str, fights: list[tuple[int, str]]) -> Json:
    card = [
        {"FightId": fight_id, "Status": fight_status, "FightNightTracking": TRACKING}
        for fight_id, fight_status in fights
    ]
    return {"LiveEventDetail": {"EventId": event_id, "Name": f"Event {event_id}",
                                "Status": status, "FightCard": card}}  # fmt: skip


def _feed(requests: list[str]) -> LiveFeed:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requests.append(path)
        if path == "/event/live/1.json":
            return httpx.Response(
                200, json=_event(1, "Final", [(11980, "Final"), (11981, "Canceled")])
            )
        if path == "/event/live/3.json":
            return httpx.Response(200, json=_event(3, "Upcoming", [(12000, "Upcoming")]))
        if path == "/fight/live/11980.json":
            return httpx.Response(200, json={"LiveFightDetail": _fight()})
        return httpx.Response(403, text="<Error>AccessDenied</Error>")

    client = httpx.Client(base_url="https://test", transport=httpx.MockTransport(handler))
    return LiveFeed(client, min_interval_s=0.0)


def test_crawl_saves_finished_events_and_is_resumable(tmp_path: Path) -> None:
    requests: list[str] = []
    feed = _feed(requests)
    first = crawl(feed, tmp_path, first_event=1, last_event=3, log=lambda _: None)
    assert (first.events_saved, first.events_missing, first.fights_saved) == (1, 1, 1)
    assert (tmp_path / "events" / "1.json.gz").exists()
    assert (tmp_path / "fights" / "11980.json.gz").exists()
    assert not (tmp_path / "events" / "3.json.gz").exists()  # not finished yet
    assert "/fight/live/11981.json" not in requests  # cancelled bout is never fetched

    requests.clear()
    second = crawl(feed, tmp_path, first_event=1, last_event=3, log=lambda _: None)
    assert (second.events_saved, second.events_cached, second.fights_saved) == (0, 1, 0)
    assert requests == ["/event/live/2.json", "/event/live/3.json"]  # only the unsaved ids


def test_parse_orients_scores_and_stats_by_corner(tmp_path: Path) -> None:
    crawl(_feed([]), tmp_path, first_event=1, last_event=1, log=lambda _: None)
    tables = parse_live(tmp_path)

    fight = tables["live_fights"].row(0, named=True)
    assert (fight["red_name"], fight["blue_name"]) == ("Josh Emmett", "Lerone Murphy")
    assert (fight["red_outcome"], fight["ending_time_s"], fight["possible_rounds"]) == (
        "Loss",
        300,
        5,
    )

    scores = tables["judge_rounds"]
    assert scores.height == 1
    assert scores.row(0, named=True) == {
        "live_fight_id": 11980,
        "judge_id": 230,
        "judge_name": "Ben Cartlidge",
        "round": 1,
        "red_score": 10,
        "blue_score": 9,
    }

    rounds = tables["live_rounds"]
    assert rounds["corner"].to_list() == ["red", "blue"]
    red = rounds.row(0, named=True)
    assert (red["sig_strikes_landed"], red["control_s"], red["ground_s"]) == (10, 5, 85)
    assert "sig_strikes_accuracy" not in rounds.columns


def test_link_matches_on_fighter_pair_within_two_days(tmp_path: Path) -> None:
    crawl(_feed([]), tmp_path, first_event=1, last_event=1, log=lambda _: None)
    live_fights = parse_live(tmp_path)["live_fights"]

    def fight(fight_id: str, a: str, b: str, day: date) -> Json:
        return {"fight_id": fight_id, "event_date": day, "fighter_a": a, "fighter_b": b,
                "pair_key": pair_key(a, b)}  # fmt: skip

    fights = pl.DataFrame(
        [
            fight("same", "Lerone Murphy", "Josh Emmett", date(2025, 4, 5)),
            fight("rematch", "Josh Emmett", "Lerone Murphy", date(2026, 4, 5)),
            fight("other", "Someone Else", "Josh Emmett", date(2025, 4, 5)),
        ]
    )
    linked = link_to_fights(fights, live_fights)
    assert linked.to_dicts() == [{"fight_id": "same", "live_fight_id": 11980, "a_is_red": False}]


def test_round_times_come_from_the_event_tracking_log(tmp_path: Path) -> None:
    crawl(_feed([]), tmp_path, first_event=1, last_event=1, log=lambda _: None)
    times = parse_round_times(tmp_path).filter(pl.col("live_fight_id") == 11980)
    assert times["round"].to_list() == [1, 2]
    first, second = times.rows(named=True)
    assert first["start_ts"] == datetime(2025, 4, 6, 2, 5, tzinfo=UTC)
    assert first["end_ts"] == datetime(2025, 4, 6, 2, 10, 20, tzinfo=UTC)
    assert second["start_ts"] == datetime(2025, 4, 6, 2, 11, 12, tzinfo=UTC)
    assert second["end_ts"] is None  # the round was never closed in the log


def test_takedowns_and_knockdowns_are_kept_with_the_clock_when_they_happened(
    tmp_path: Path,
) -> None:
    crawl(_feed([]), tmp_path, first_event=1, last_event=1, log=lambda _: None)
    actions = parse_actions(tmp_path).filter(pl.col("live_fight_id") == 11980)
    assert actions.height == 1  # the starts, ends and walkout are not actions
    row = actions.row(0, named=True)
    assert (row["type"], row["fighter_id"], row["round"], row["elapsed_s"]) == (
        "takedown",
        7,
        2,
        48,
    )
