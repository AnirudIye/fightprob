"""Record when each entry of UFC's live tracking log first appears, while a card is on.

UFC's live event JSON, the feed `fightprob.data.ufc_live` saves after each card, carries
every fight's tracking log: round starts and ends, knockdowns, takedowns and the rest,
each with a `Timestamp`. In the saved files that timestamp is the moment on the fight
clock, not when the entry was posted, so how late the feed is can only be measured by
reading it while the card is on. The watcher reads the event every ~2 s and appends, for
every entry that appears, changes or disappears, the time of the read that first showed
it and of the read before, which between them bound when it was posted.

Read-only and deliberately slow: one request at a time, a User-Agent that says what it
is, and it stops when the feed refuses a request. While reads fail (timeouts, server
errors) it waits longer between them and carries on. UFC.com's terms restrict automated
access, so running it is the owner's decision.

Layout of a recording, `<root>/<date>/event-<id>/`:

    polls.jsonl     one line per read: when, the HTTP status, cache headers, live clock
    changes.jsonl   one line per entry added, changed or removed, with the read times
    event.json      the event as last read (fighters and corners, for the report)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import IO, Any

import httpx

from fightprob.data.ufc_live import BASE_URL

Json = dict[str, Any]
Key = tuple[int, str]

USER_AGENT = "fightprob-feed-watch/0.1 (read-only research recorder; one request every 2 s)"
INTERVAL_S = 2.0
IDLE_INTERVAL_S = 60.0
MAX_HOURS = 10.0
# Fast reading starts this long before the card's first segment is due.
WARMUP = timedelta(minutes=15)
# After a timeout or server error the wait doubles, up to this, until a read works again; a
# refusal (4xx) stops at once. On both live cards the feed's 502s came two to four in a row.
MAX_BACKOFF_S = 16.0
# The feed is served by CloudFront: these say how old the copy that came back was.
HEADERS = ("date", "age", "last-modified", "etag", "x-cache", "cache-control")
# The search for tonight's card only accepts one starting in this window around now.
FIND_BEFORE = timedelta(hours=12)
FIND_AHEAD = timedelta(hours=36)

POLLS = "polls.jsonl"
CHANGES = "changes.jsonl"
LATEST = "event.json"


def utc_now() -> datetime:
    return datetime.now(UTC)


def feed_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """A client for the live feed that says who is asking."""
    return httpx.Client(
        base_url=BASE_URL, timeout=10.0, headers={"User-Agent": USER_AGENT}, transport=transport
    )


@dataclass(frozen=True)
class Poll:
    sent_ts: datetime
    received_ts: datetime
    status: int | None  # None when no response came back
    headers: dict[str, str]
    event: Json | None
    error: str | None = None

    @property
    def refused(self) -> bool:
        """The feed answered but would not serve the event: stop rather than ask again."""
        return self.status is not None and 400 <= self.status < 500


def fetch(client: httpx.Client, event_id: int, now: Callable[[], datetime] = utc_now) -> Poll:
    """One read of the event's live JSON. Never raises for a network or server fault."""
    sent = now()
    try:
        response = client.get(f"/event/live/{event_id}.json")
    except httpx.TransportError as error:
        return Poll(sent, now(), None, {}, None, f"{type(error).__name__}: {error}")
    received = now()
    headers = {name: response.headers[name] for name in HEADERS if name in response.headers}
    if response.status_code != 200:
        reason = f"HTTP {response.status_code}"
        return Poll(sent, received, response.status_code, headers, None, reason)
    try:
        payload = response.json()
    except ValueError:
        payload = None
    event = payload.get("LiveEventDetail") if isinstance(payload, dict) else None
    if not isinstance(event, dict):
        return Poll(sent, received, 200, headers, None, "no LiveEventDetail in the response")
    return Poll(sent, received, 200, headers, event)


def entries(event: Json) -> dict[Key, Json]:
    """Every entry of the card's tracking logs, keyed by fight and entry id."""
    found: dict[Key, Json] = {}
    for fight in event.get("FightCard") or []:
        for action in fight.get("FightNightTracking") or []:
            entry_id = action.get("ActionId")
            # Every logged entry seen so far has an id; one without is still kept.
            key = str(entry_id) if entry_id is not None else json.dumps(action, sort_keys=True)
            found[(fight["FightId"], key)] = action
    return found


def _iso(moment: datetime | None) -> str | None:
    return moment.isoformat() if moment else None


def _change(
    change: str, key: Key, action: Json, poll: int, seen: datetime, before: datetime | None
) -> Json:
    fight_id, entry_key = key
    return {
        "poll": poll,
        "seen_ts": _iso(seen),
        "previous_poll_ts": _iso(before),  # the last read without this version, if any
        "change": change,
        "fight_id": fight_id,
        "key": entry_key,
        "action_id": action.get("ActionId"),
        "type": action.get("Type"),
        "fighter_id": action.get("FighterId"),
        "round": action.get("RoundNumber"),
        "round_time": action.get("RoundTime"),
        "timestamp": action.get("Timestamp"),
        "action": action,
    }


class Tracker:
    """The tracking log as last read, and what each new read changed in it."""

    def __init__(self) -> None:
        self.entries: dict[Key, Json] = {}
        self.last_read: datetime | None = None

    def update(self, event: Json, read_ts: datetime, poll: int) -> list[Json]:
        current = entries(event)
        before = self.last_read
        rows = []
        for key, action in current.items():
            if self.entries.get(key) != action:
                change = "added" if key not in self.entries else "changed"
                rows.append(_change(change, key, action, poll, read_ts, before))
        for key, action in self.entries.items():
            if key not in current:
                rows.append(_change("removed", key, action, poll, read_ts, before))
        self.entries, self.last_read = current, read_ts
        return rows

    def replay(self, rows: Iterable[Json], last_read: datetime | None) -> None:
        """Rebuild the log from a recording, so a restarted watch adds only what is new."""
        for row in rows:
            key = (row["fight_id"], row["key"])
            if row["change"] == "removed":
                self.entries.pop(key, None)
            else:
                self.entries[key] = row["action"]
        self.last_read = last_read


def read_jsonl(path: Path) -> list[Json]:
    """The lines of a JSONL file; a line cut short by a crash is skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def resume(folder: Path) -> tuple[Tracker, int]:
    """The tracker as an earlier run on this folder left it, and how many reads it made."""
    polls = read_jsonl(folder / POLLS)
    last_read = next((p["received_ts"] for p in reversed(polls) if p["error"] is None), None)
    tracker = Tracker()
    tracker.replay(
        read_jsonl(folder / CHANGES), datetime.fromisoformat(last_read) if last_read else None
    )
    return tracker, len(polls)


def card_starts(event: Json) -> list[datetime]:
    """The event's start and each card segment's, as the feed lists them."""
    stamps = [event.get("StartTime")]
    stamps += [fight.get("CardSegmentStartTime") for fight in event.get("FightCard") or []]
    return [datetime.fromisoformat(stamp) for stamp in stamps if stamp]


def interval_for(event: Json, now: datetime, interval_s: float, idle_interval_s: float) -> float:
    """Seconds to the next read: `interval_s` from shortly before the card is due, and
    `idle_interval_s` while it is further off (never overshooting the warm-up)."""
    starts = card_starts(event)
    if not starts:
        return interval_s
    until_warm = (min(starts) - WARMUP - now).total_seconds()
    if until_warm <= 0:
        return interval_s
    return max(interval_s, min(idle_interval_s, until_warm))


def _poll_row(index: int, poll: Poll, changes: int, logged: int) -> Json:
    event = poll.event or {}
    return {
        "poll": index,
        "sent_ts": _iso(poll.sent_ts),
        "received_ts": _iso(poll.received_ts),
        "status": poll.status,
        "error": poll.error,
        "headers": poll.headers,
        "event_status": event.get("Status"),
        "live_fight_id": event.get("LiveFightId"),
        "live_round": event.get("LiveRoundNumber"),
        "live_round_elapsed": event.get("LiveRoundElapsedTime"),
        "entries": logged,
        "changes": changes,
    }


def _append(handle: IO[str], rows: Iterable[Json]) -> None:
    for row in rows:
        handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    handle.flush()


def _write_json(path: Path, payload: Json) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def _describe(row: Json) -> str:
    seen = datetime.fromisoformat(row["seen_ts"])
    where = f"R{row['round']} {row['round_time']} " if row["round"] else ""
    who = f" by {row['fighter_id']}" if row["fighter_id"] else ""
    return f"{seen:%H:%M:%S} fight {row['fight_id']}: {where}{row['type']}{who} {row['change']}"


@dataclass
class WatchSummary:
    polls: int = 0
    failed: int = 0
    changes: int = 0
    knockdowns: int = 0
    stopped: str = ""
    gave_up: bool = False  # the feed refused a request


def watch(
    client: httpx.Client,
    event_id: int,
    folder: Path,
    *,
    interval_s: float = INTERVAL_S,
    idle_interval_s: float = IDLE_INTERVAL_S,
    max_hours: float = MAX_HOURS,
    now: Callable[[], datetime] = utc_now,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> WatchSummary:
    """Read the event until it is final, the time limit passes, the feed refuses a
    request, or the user presses Ctrl-C. A failed read is tried again, further apart each
    time up to `MAX_BACKOFF_S`. Every read is on disk as soon as it is made, and a second
    run on the same folder carries on where the first left."""
    folder.mkdir(parents=True, exist_ok=True)
    tracker, earlier = resume(folder)
    summary = WatchSummary()
    started = monotonic()
    errors = 0
    pace = 0.0
    with (
        (folder / POLLS).open("a", encoding="utf-8") as polls,
        (folder / CHANGES).open("a", encoding="utf-8") as changes,
    ):
        try:
            while True:
                tick = monotonic()
                poll = fetch(client, event_id, now)
                index = earlier + summary.polls
                summary.polls += 1
                rows: list[Json] = []
                if poll.event is not None:
                    rows = tracker.update(poll.event, poll.received_ts, index)
                _append(changes, rows)  # before the read itself, so a resume never skips them
                _append(polls, [_poll_row(index, poll, len(rows), len(tracker.entries))])
                if poll.event is not None and (rows or index == earlier):
                    _write_json(folder / LATEST, poll.event)
                if rows and rows[0]["previous_poll_ts"] is None:
                    log(f"{len(rows)} entries already in the log; when they were posted is unknown")
                else:
                    for row in rows:
                        log(_describe(row))
                        if row["change"] == "added" and row["type"] == "knockdown":
                            summary.knockdowns += 1
                summary.changes += len(rows)

                if poll.event is None:
                    errors += 1
                    summary.failed += 1
                    log(f"read {index} failed: {poll.error}")
                    if poll.refused:
                        summary.gave_up = True
                        summary.stopped = f"the feed refused ({poll.error})"
                        break
                    wait = min(interval_s * 2**errors, MAX_BACKOFF_S)
                else:
                    if errors:
                        log(f"read {index} worked again after {errors} failed")
                    errors = 0
                    if poll.event.get("Status") == "Final":
                        summary.stopped = "the card is final"
                        break
                    wait = interval_for(poll.event, poll.received_ts, interval_s, idle_interval_s)
                    if wait != pace:
                        log(f"reading every {wait:.0f} s")
                        pace = wait
                if monotonic() + wait - started > max_hours * 3600:
                    summary.stopped = f"the time limit of {max_hours:g} h"
                    break
                sleep(max(0.0, tick + wait - monotonic()))
        except KeyboardInterrupt:
            summary.stopped = "stopped by hand"
    return summary


def folder_for(root: Path, event_id: int, today: date) -> Path:
    """Where to record an event: an earlier recording of it, or a new one under today."""
    earlier = sorted(root.glob(f"*/event-{event_id}"))
    return earlier[-1] if earlier else root / today.isoformat() / f"event-{event_id}"


def candidate_ids(saved_events: Path, spread: int = 15) -> list[int]:
    """Event ids near the newest one crawled that are not saved yet. Ids are handed out
    when a card is announced, not in date order, so tonight's can sit below the newest."""
    saved = {int(path.name.split(".")[0]) for path in saved_events.glob("*.json.gz")}
    if not saved:
        return []
    top = max(saved)
    return [i for i in range(top - spread, top + spread + 1) if i not in saved]


def find_event(
    client: httpx.Client,
    candidates: Iterable[int],
    *,
    interval_s: float = INTERVAL_S,
    now: Callable[[], datetime] = utc_now,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> tuple[int, Json] | None:
    """The unfinished event among `candidates` whose card starts nearest now, within 12 h
    before to 36 h after. Missing ids are expected; an id the feed fails to serve twice
    (timeouts, server errors) is skipped and named, and a rate limit stops the search."""
    best: tuple[float, int, Json] | None = None
    unread: list[int] = []
    for count, event_id in enumerate(candidates):
        if count:
            sleep(interval_s)
        poll = fetch(client, event_id, now)
        if poll.status is None or poll.status >= 500:
            sleep(interval_s * 2)
            poll = fetch(client, event_id, now)
        if poll.status == 429:
            log(f"event {event_id}: {poll.error}; stopping the search")
            break
        if poll.status is None or poll.status >= 500:
            log(f"event {event_id}: {poll.error} twice; skipped")
            unread.append(event_id)
            continue
        event, starts = poll.event, card_starts(poll.event or {})
        if event is None or event.get("Status") == "Final" or not starts:
            continue
        start = min(starts)
        if not poll.received_ts - FIND_BEFORE <= start <= poll.received_ts + FIND_AHEAD:
            continue
        gap = abs((start - poll.received_ts).total_seconds())
        if best is None or gap < best[0]:
            best = (gap, event_id, event)
    if unread:
        log(f"events {unread} could not be read; if tonight's card is one, pass --event")
    return (best[1], best[2]) if best else None
