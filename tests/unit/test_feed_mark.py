import io
import json
from datetime import UTC, datetime, timedelta

import pytest

from fightprob.feed import mark as marks

BELL = datetime(2026, 10, 18, 2, 0, tzinfo=UTC)


def test_typed_lines_become_marks() -> None:
    assert marks.parse("") == ("round_end", "")
    assert marks.parse("k red dropped") == ("knockdown", "red dropped")
    assert marks.parse("S") == ("round_start", "")
    assert marks.parse("stream froze") == ("note", "stream froze")


def test_each_mark_is_written_with_the_time_the_key_was_pressed() -> None:
    lines = iter(["", "k", "q", "never read"])
    times = iter([BELL, BELL + timedelta(seconds=5), BELL + timedelta(seconds=9)])
    handle = io.StringIO()
    count = marks.mark(lambda: next(lines), handle, now=lambda: next(times), log=lambda _: None)
    written = [json.loads(line) for line in handle.getvalue().splitlines()]
    assert count == 2
    assert [(row["kind"], row["ts"]) for row in written] == [
        ("round_end", BELL.isoformat()),
        ("knockdown", (BELL + timedelta(seconds=5)).isoformat()),
    ]


def test_a_mark_is_compared_with_the_nearest_logged_moment_of_its_kind() -> None:
    def logged(kind: str, moment: datetime, seen_after: float) -> dict[str, object]:
        return {"change": "added", "type": kind, "fight_id": 7, "round": 1,
                "timestamp": moment.isoformat(),
                "seen_ts": (moment + timedelta(seconds=seen_after)).isoformat()}  # fmt: skip

    changes = [
        logged("round_end", BELL - timedelta(minutes=6), 4),  # the round before
        logged("round_end", BELL, 4),
        logged("knockdown", BELL + timedelta(seconds=10), 30),
    ]
    found = marks.delays(
        [{"ts": (BELL + timedelta(seconds=52)).isoformat(), "kind": "round_end"},
         {"ts": (BELL + timedelta(minutes=20)).isoformat(), "kind": "round_end"},
         {"ts": BELL.isoformat(), "kind": "note"}],
        changes,
    )  # fmt: skip
    first, missing = found.iter_rows(named=True)
    assert first["stream_behind_s"] == pytest.approx(52)
    assert first["feed_behind_s"] == pytest.approx(4)
    assert first["stream_vs_feed_s"] == pytest.approx(48)
    assert missing["stream_behind_s"] is None  # nothing of its kind within five minutes
