"""Rehearse `paper live` on a past card from saved data.

The recorder's log is made up from the saved event: every tracking entry appears
`posting_delay` after its timestamp. The fight's page shows only the rounds whose end has
been logged, with the result taken off. Kalshi has no saved order books for the prop markets,
so a book is made from the trade tape: the purchases in the rest of the break (the next
30 s) stand as the asks; a longer window would let in trades made after a fight was over. The
trader itself is the one `paper live` runs, on a clock that steps a second at a time.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

Json = dict[str, Any]


@dataclass
class Clock:
    now: datetime

    def __call__(self) -> datetime:
        return self.now


def load_gz(path: Path) -> Json:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload: Json = json.load(handle)
    return payload


def tracking_times(event: Json) -> list[datetime]:
    return [
        datetime.fromisoformat(action["Timestamp"])
        for fight in event.get("FightCard") or []
        for action in fight.get("FightNightTracking") or []
        if action.get("Timestamp")
    ]


def write_recording(
    event: Json, folder: Path, posting_delay: timedelta
) -> tuple[datetime, datetime]:
    """A recorder's folder for a finished event, as if read live; returns the first and
    last moment an entry appears."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for fight in event.get("FightCard") or []:
        for action in fight.get("FightNightTracking") or []:
            if not action.get("Timestamp"):
                continue
            seen = datetime.fromisoformat(action["Timestamp"]) + posting_delay
            rows.append(
                {"seen_ts": seen.isoformat(), "change": "added", "fight_id": fight["FightId"],
                 "key": str(action.get("ActionId")), "type": action.get("Type"),
                 "round": action.get("RoundNumber"), "timestamp": action["Timestamp"],
                 "action": action}
            )  # fmt: skip
    rows.sort(key=lambda row: row["seen_ts"])
    first = datetime.fromisoformat(rows[0]["seen_ts"])
    last = datetime.fromisoformat(rows[-1]["seen_ts"])
    with (folder / "changes.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    polls = [
        {"received_ts": (first - timedelta(minutes=1)).isoformat(), "event_status": "Live"},
        {"received_ts": (last + timedelta(minutes=1)).isoformat(), "event_status": "Final"},
    ]
    (folder / "polls.jsonl").write_text("".join(json.dumps(p) + "\n" for p in polls))
    (folder / "event.json").write_text(json.dumps(event))
    return first, last


def fight_pages(event: Json, fights_dir: Path, clock: Clock) -> Callable[[int], Json | None]:
    """A fight's saved page as it stood at the clock's time: the statistics of rounds whose
    end was logged by then, and no result."""
    ends: dict[int, dict[int, datetime]] = {}
    for fight in event.get("FightCard") or []:
        for action in fight.get("FightNightTracking") or []:
            if action.get("Type") == "round_end" and action.get("RoundNumber"):
                moment = datetime.fromisoformat(action["Timestamp"])
                ends.setdefault(int(fight["FightId"]), {})[int(action["RoundNumber"])] = moment

    def page(live_fight_id: int) -> Json | None:
        path = fights_dir / f"{live_fight_id}.json.gz"
        if not path.exists():
            return None
        saved = load_gz(path)
        shown = {r for r, moment in ends.get(live_fight_id, {}).items() if moment <= clock()}
        stats = [
            {
                **fighter,
                "Rounds": [e for e in fighter.get("Rounds") or [] if e.get("RoundNumber") in shown],
            }
            for fighter in saved.get("RoundStats") or []
        ]
        return {**saved, "Status": "Live", "Result": {}, "RoundStats": stats}

    return page
