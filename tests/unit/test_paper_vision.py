import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fightprob.paper.vision import (
    DEFAULT_DELAY_S,
    LATE_GROUND_S,
    TOLERANCE_S,
    check,
    feed_seconds,
    stream_delay,
    summarise,
    watched,
)
from fightprob.video import position


def test_the_feeds_seconds_in_each_state_are_read_for_one_round() -> None:
    page = {
        "RoundStats": [
            {"FighterId": 1, "Rounds": [
                {"RoundNumber": 1, "DistanceTime": "3:10", "ClinchTime": "0:50",
                 "GroundTime": "1:00"},
                {"RoundNumber": 2, "DistanceTime": "2:00"},
            ]},
        ]
    }  # fmt: skip
    assert feed_seconds(page, 1) == {"distance_s": 190.0, "clinch_s": 50.0, "ground_s": 60.0}
    assert feed_seconds(page, 2) is None  # the round's other times are not posted yet
    assert feed_seconds(page, 3) is None and feed_seconds({}, 1) is None


def test_the_check_needs_the_video_to_agree_and_the_round_not_to_end_on_the_ground() -> None:
    feed = {"distance_s": 180.0, "clinch_s": 60.0, "ground_s": 60.0}

    def seen(clinch: float, ground: float, late: float | None = 0.0) -> dict[str, float | None]:
        return {"clinch_s": clinch, "ground_s": ground, "late_ground_s": late}

    edge = check(feed, seen(60.0 + TOLERANCE_S, 60.0 - TOLERANCE_S))
    assert edge["allows"] and edge["why"] == "video agrees"  # the tolerance is inclusive
    over = check(feed, seen(60.0, 60.0 + TOLERANCE_S + 1))
    assert not over["allows"] and over["ground_gap_s"] == TOLERANCE_S + 1
    down = check(feed, seen(60.0, 60.0, LATE_GROUND_S))
    assert not down["allows"] and down["why"] == "round ended on the ground"
    unseen = check(feed, seen(60.0, 60.0, None))  # nothing seen in the last minute
    assert unseen["allows"]
    assert check(None, seen(60.0, 60.0))["why"] == "no feed seconds"
    assert check(feed, None)["why"] == "no video"


def _changes(start: datetime, end: datetime, left: str = "0:00") -> list[dict[str, object]]:
    rows = []
    for kind, moment in (("round_start", start), ("round_end", end)):
        rows.append({"change": "added", "fight_id": 13300, "type": kind, "round": 1,
                     "round_time": left if kind == "round_end" else "5:00",
                     "timestamp": moment.isoformat(), "seen_ts": moment.isoformat()})  # fmt: skip
    return rows


def _write(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_the_live_reader_waits_for_the_stream_then_sums_the_round(tmp_path: Path) -> None:
    start = datetime(2026, 10, 24, 2, 0, tzinfo=UTC)
    end = start + timedelta(seconds=300)
    changes = _write(tmp_path / "changes.jsonl", _changes(start, end))
    # The stream runs 30 s behind: the round shows from +30 s to +330 s, ten looks a second,
    # 4 minutes apart and the last minute on the ground.
    looks = [
        {"ts": (start + timedelta(seconds=30 + n / 10)).isoformat(),
         "state": position.DISTANCE if n < 2400 else position.GROUND}
        for n in range(3000)
    ] + [{"ts": (end + timedelta(seconds=31)).isoformat(), "state": position.UNSEEN}]  # fmt: skip
    marks = _write(tmp_path / "marks.jsonl", [{"ts": (end + timedelta(seconds=30)).isoformat(),
                                               "kind": "round_end", "note": ""}])  # fmt: skip
    path = tmp_path / "looks.jsonl"
    _write(path, looks[:2999])  # the stream has not reached the horn yet
    seen = watched(path, changes, marks)
    assert seen({"live_fight_id": 13300}, 1) is None
    _write(path, looks)
    summary = seen({"live_fight_id": 13300}, 1)
    assert summary is not None and summary["delay_s"] == pytest.approx(30.0)
    assert summary["distance_s"] == pytest.approx(240.0, abs=1.0)
    assert summary["ground_s"] == pytest.approx(60.0, abs=1.0)
    assert summary["late_ground_s"] == pytest.approx(60.0, abs=1.0)
    assert summary["covered"] == pytest.approx(1.0, abs=0.01) and summary["seen_share"] == 1.0
    assert check({"clinch_s": 0.0, "ground_s": 60.0}, summary)["why"] == "round ended on the ground"
    assert seen({"live_fight_id": 13300}, 2) is None  # a round the feed has not ended
    # A feed entry taken back is gone.
    removed = {**_changes(start, end)[1], "change": "removed"}
    _write(tmp_path / "changes.jsonl", [*_changes(start, end), removed])
    assert seen({"live_fight_id": 13300}, 1) is None


def test_a_video_that_saw_too_little_cannot_vouch_for_a_round() -> None:
    feed = {"distance_s": 280.0, "clinch_s": 20.0, "ground_s": 0.0}
    times = [n / 10 for n in range(3000)]
    blind = summarise(times, [position.UNSEEN] * 3000, 300.0, 300.0)
    assert check(feed, blind)["why"] == "video unclear"
    # Looks over only the first half of the round's stretch: half of it covered.
    half = summarise(times[:1500], [position.DISTANCE] * 1500, 300.0, 300.0)
    assert half["covered"] == pytest.approx(0.5, abs=0.01)
    assert check(feed, half)["why"] == "video unclear"
    whole = summarise(times, [position.DISTANCE] * 3000, 300.0, 300.0)
    assert check(feed, whole)["why"] == "video agrees"


def test_feed_times_still_at_zero_are_not_posted_yet() -> None:
    zero = {"DistanceTime": "0:00", "ClinchTime": "0:00", "GroundTime": "0:00"}
    page = {"RoundStats": [{"Rounds": [{"RoundNumber": 1, **zero}]}]}
    assert feed_seconds(page, 1) is None


def test_without_marks_the_stream_is_taken_to_run_the_default_delay_behind() -> None:
    start = datetime(2026, 10, 24, 2, 0, tzinfo=UTC)
    assert stream_delay([], _changes(start, start + timedelta(seconds=300))) == DEFAULT_DELAY_S


def test_a_finished_round_is_as_long_as_the_clock_ran(tmp_path: Path) -> None:
    # A rehearsal's made-up log keeps the time left only inside the feed's action.
    start = datetime(2026, 10, 24, 2, 0, tzinfo=UTC)
    end = start + timedelta(seconds=170)
    rows = _changes(start, end)
    for row in rows:
        row.pop("round_time")
        row["action"] = {"RoundTime": "2:10" if row["type"] == "round_end" else "5:00"}
    moments = [start + timedelta(seconds=45 + n / 10) for n in range(1800)]
    looks = [{"ts": moment.isoformat(), "state": position.DISTANCE} for moment in moments]
    seen = watched(_write(tmp_path / "looks.jsonl", looks), _write(tmp_path / "c.jsonl", rows))
    summary = seen({"live_fight_id": 13300}, 1)
    assert summary is not None and summary["distance_s"] == pytest.approx(170.0)
