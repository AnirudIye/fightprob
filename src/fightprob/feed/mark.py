"""How far behind the cage a video stream runs: marks typed while watching, against the feed.

While the stream plays, the owner presses Enter the moment it shows a round ending (or types
`k` for a knockdown, `s` for a round starting). Each mark is the computer's time when the
key was pressed. The feed's tracking log (as the recorder kept it) gives the cageside time of
the same moment, so the difference is how late the stream is, plus the owner's reaction
time (a few tenths of a second).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import IO, Any

import polars as pl

Json = dict[str, Any]

KINDS = {"": "round_end", "k": "knockdown", "s": "round_start"}
# A mark is matched to the nearest logged moment of its kind within this.
WINDOW = timedelta(minutes=5)
HELP = "Enter = a round ends, k = knockdown, s = a round starts, anything else is a note, q = quit"


def parse(line: str) -> tuple[str, str]:
    """(kind, note) for one typed line."""
    text = line.strip()
    head, rest = (text.split(" ", 1) + [""])[:2] if text else ("", "")
    if head.lower() in KINDS:
        return KINDS[head.lower()], rest.strip()
    return "note", text


def mark(
    read_line: Callable[[], str], handle: IO[str], *,
    now: Callable[[], datetime] = lambda: datetime.now(UTC), log: Callable[[str], None] = print,
) -> int:  # fmt: skip
    """Append a mark for every line until `q` or the end of input; each is on disk at once."""
    count = 0
    while True:
        try:
            line = read_line()
        except EOFError:
            break
        moment = now()  # taken before anything else, as close to the key press as possible
        if line.strip().lower() == "q":
            break
        kind, note = parse(line)
        handle.write(json.dumps({"ts": moment.isoformat(), "kind": kind, "note": note}) + "\n")
        handle.flush()
        count += 1
        shown = f"{moment.astimezone():%H:%M:%S.%f}"[:-3]  # the computer's local time
        log(f"{shown}  {kind}" + (f"  ({note})" if note else ""))
    return count


def delays(marks: list[Json], changes: list[Json]) -> pl.DataFrame:
    """Each mark beside the logged moment it was for: the nearest entry of the same kind
    within five minutes. `stream_behind_s` is the mark less the cageside time,
    `feed_behind_s` how late the feed posted it, `stream_vs_feed_s` the mark less that."""
    logged = [row for row in changes if row.get("change") in ("added", "changed")]
    rows = []
    for item in marks:
        if item["kind"] not in KINDS.values():
            continue
        when = datetime.fromisoformat(item["ts"])
        best: tuple[float, Json] | None = None
        for row in logged:
            if row.get("type") != item["kind"] or not row.get("timestamp"):
                continue
            gap = (when - datetime.fromisoformat(row["timestamp"])).total_seconds()
            if abs(gap) <= WINDOW.total_seconds() and (best is None or abs(gap) < abs(best[0])):
                best = (gap, row)
        if best is None:
            rows.append({"mark_ts": when, "kind": item["kind"], "note": item.get("note")})
            continue
        gap, row = best
        seen = datetime.fromisoformat(row["seen_ts"])
        moment = datetime.fromisoformat(row["timestamp"])
        rows.append(
            {
                "mark_ts": when, "kind": item["kind"], "note": item.get("note"),
                "fight_id": row.get("fight_id"), "round": row.get("round"),
                "logged_ts": moment, "stream_behind_s": gap,
                "feed_behind_s": (seen - moment).total_seconds(),
                "stream_vs_feed_s": (when - seen).total_seconds(),
            }
        )  # fmt: skip
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "mark_ts": pl.Datetime("us", "UTC"), "kind": pl.String, "note": pl.String,
        "fight_id": pl.Int64, "round": pl.Int32, "logged_ts": pl.Datetime("us", "UTC"),
        "stream_behind_s": pl.Float64, "feed_behind_s": pl.Float64, "stream_vs_feed_s": pl.Float64,
    }  # fmt: skip
    return pl.DataFrame(rows, schema=schema)
