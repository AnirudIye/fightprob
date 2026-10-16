"""UFC's public live-stats feed: per-round judges' scores and position-time statistics.

The feed is an undocumented static JSON API behind the UFC website. Events and fights
are numbered consecutively, so the crawl walks event ids and saves each response
verbatim (gzipped) under data/raw/ufc_live/. Nothing from it is redistributed.
"""

from __future__ import annotations

import gzip
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from fightprob.data.names import normalise_name, pair_key

BASE_URL = "https://d29dxerjsp82wz.cloudfront.net/api/v3"
DEFAULT_LAST_EVENT = 1400

Json = dict[str, Any]


class LiveFeed:
    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        min_interval_s: float = 0.15,
        max_retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client or httpx.Client(base_url=BASE_URL, timeout=30.0)
        self._min_interval_s = min_interval_s
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._last_request = float("-inf")
        self.requests_made = 0

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str, key: str) -> Json | None:
        """Return the payload under `key`, or None when the id does not exist."""
        for attempt in range(self._max_retries + 1):
            wait = self._min_interval_s - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = self._clock()
            self.requests_made += 1
            try:
                response = self._client.get(path)
            except httpx.TransportError:
                if attempt == self._max_retries:
                    raise
                self._sleep(min(2.0**attempt, 30.0))
                continue
            if response.status_code >= 500 and attempt < self._max_retries:
                self._sleep(min(2.0**attempt, 30.0))
                continue
            if response.status_code != 200:
                return None
            try:
                detail = response.json().get(key)
            except ValueError:
                return None
            return detail if isinstance(detail, dict) else None
        return None

    def event(self, event_id: int) -> Json | None:
        return self._get(f"/event/live/{event_id}.json", "LiveEventDetail")

    def fight(self, fight_id: int) -> Json | None:
        return self._get(f"/fight/live/{fight_id}.json", "LiveFightDetail")


def _save(path: Path, payload: Json) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    tmp.replace(path)


def _load(path: Path) -> Json:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload: Json = json.load(handle)
    return payload


@dataclass
class CrawlSummary:
    events_saved: int = 0
    events_cached: int = 0
    events_missing: int = 0
    fights_saved: int = 0


def crawl(
    feed: LiveFeed,
    root: Path,
    *,
    first_event: int = 1,
    last_event: int = DEFAULT_LAST_EVENT,
    log: Callable[[str], None] = print,
) -> CrawlSummary:
    """Save every finished event and fight. Files already on disk are not re-fetched."""
    summary = CrawlSummary()
    for event_id in range(first_event, last_event + 1):
        event_path = root / "events" / f"{event_id}.json.gz"
        if event_path.exists():
            event = _load(event_path)
            summary.events_cached += 1
        else:
            fetched = feed.event(event_id)
            if fetched is None or not fetched.get("FightCard"):
                summary.events_missing += 1
                continue
            event = fetched
            if event.get("Status") != "Final":
                continue  # upcoming or in progress: pick it up on a later crawl
        saved = 0
        for card_entry in event["FightCard"]:
            fight_path = root / "fights" / f"{card_entry['FightId']}.json.gz"
            if fight_path.exists() or card_entry.get("Status") != "Final":
                continue
            fight = feed.fight(card_entry["FightId"])
            if fight is not None:
                _save(fight_path, fight)
                saved += 1
        summary.fights_saved += saved
        if not event_path.exists():
            _save(event_path, event)  # written last: its presence marks the event complete
            summary.events_saved += 1
            log(f"event {event_id}: {event.get('Name')} ({saved} fights)")
    return summary


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _clock(value: str) -> int | None:
    match = re.fullmatch(r"(\d+):(\d\d)", value)
    return int(match[1]) * 60 + int(match[2]) if match else None


def _ts(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _full_name(fighter: Json) -> str:
    name = fighter.get("Name") or {}
    return " ".join(part for part in (name.get("FirstName"), name.get("LastName")) if part)


def _fight_row(fight: Json) -> Json | None:
    corners = {f.get("Corner"): f for f in fight.get("Fighters") or []}
    if set(corners) != {"Red", "Blue"}:
        return None
    red, blue = corners["Red"], corners["Blue"]
    event = fight.get("Event") or {}
    result = fight.get("Result") or {}
    return {
        "live_fight_id": fight["FightId"],
        "live_event_id": event.get("EventId"),
        "event_name": event.get("Name"),
        "event_start_ts": _ts(event.get("StartTime")),
        "card_segment_start_ts": _ts(fight.get("CardSegmentStartTime")),
        "red_id": red["FighterId"],
        "blue_id": blue["FighterId"],
        "red_name": _full_name(red),
        "blue_name": _full_name(blue),
        "red_outcome": (red.get("Outcome") or {}).get("Outcome"),
        "red_dob": red.get("DOB"),
        "blue_dob": blue.get("DOB"),
        "red_reach": red.get("Reach"),
        "blue_reach": blue.get("Reach"),
        "red_height": red.get("Height"),
        "blue_height": blue.get("Height"),
        "red_stance": red.get("Stance"),
        "blue_stance": blue.get("Stance"),
        "method": result.get("Method"),
        "ending_round": result.get("EndingRound"),
        "ending_time_s": _clock(result.get("EndingTime") or ""),
        "possible_rounds": (fight.get("RuleSet") or {}).get("PossibleRounds"),
        "official_stats": fight.get("OfficialStats"),
    }


def _score_rows(fight: Json, red_id: int, blue_id: int) -> list[Json]:
    rows = []
    for judge in (fight.get("Result") or {}).get("RoundScores") or []:
        name = " ".join(
            part for part in (judge.get("JudgeFirstName"), judge.get("JudgeLastName")) if part
        )
        for round_entry in judge.get("Rounds") or []:
            scores = {f["FighterId"]: f.get("Score") for f in round_entry.get("Fighters") or []}
            if scores.get(red_id) is None or scores.get(blue_id) is None:
                continue
            rows.append(
                {
                    "live_fight_id": fight["FightId"],
                    "judge_id": judge.get("JudgeId"),
                    "judge_name": name,
                    "round": round_entry["RoundNumber"],
                    "red_score": scores[red_id],
                    "blue_score": scores[blue_id],
                }
            )
    return rows


def _round_rows(fight: Json, red_id: int) -> list[Json]:
    rows = []
    for fighter in fight.get("RoundStats") or []:
        corner = "red" if fighter.get("FighterId") == red_id else "blue"
        for round_entry in fighter.get("Rounds") or []:
            row: Json = {"live_fight_id": fight["FightId"], "corner": corner}
            for key, value in round_entry.items():
                if isinstance(value, str):
                    row[_snake(key).removesuffix("_time") + "_s"] = _clock(value)
                elif isinstance(value, int | float) and not key.endswith("Accuracy"):
                    row[_snake(key)] = int(value)
            rows.append(row)
    return rows


def parse_live(root: Path) -> dict[str, pl.DataFrame]:
    """Parse the saved fight files into fights, judge-round scores and round statistics."""
    fights: list[Json] = []
    scores: list[Json] = []
    rounds: list[Json] = []
    for path in sorted((root / "fights").glob("*.json.gz")):
        fight = _load(path)
        row = _fight_row(fight)
        if row is None:
            continue
        fights.append(row)
        scores += _score_rows(fight, row["red_id"], row["blue_id"])
        rounds += _round_rows(fight, row["red_id"])
    return {
        "live_fights": pl.DataFrame(fights, infer_schema_length=None),
        "judge_rounds": pl.DataFrame(scores, infer_schema_length=None),
        "live_rounds": pl.DataFrame(rounds, infer_schema_length=None),
    }


def parse_round_times(root: Path) -> pl.DataFrame:
    """Wall-clock start and end of every round, from the event files' tracking log.

    The log is entered at cageside as the fight happens and is only present in the
    event responses, not the fight ones. A round logged twice (a restart, or an
    operator correction) keeps its earliest start and its latest end.
    """
    rows = []
    for path in sorted((root / "events").glob("*.json.gz")):
        for entry in _load(path).get("FightCard") or []:
            for action in entry.get("FightNightTracking") or []:
                if action.get("Type") in ("round_start", "round_end") and action.get("RoundNumber"):
                    rows.append(
                        {
                            "live_fight_id": entry["FightId"],
                            "round": action["RoundNumber"],
                            "type": action["Type"],
                            "ts": _ts(action.get("Timestamp")),
                        }
                    )
    log = pl.DataFrame(
        rows,
        schema={
            "live_fight_id": pl.Int64,
            "round": pl.Int32,
            "type": pl.String,
            "ts": pl.Datetime("us", "UTC"),
        },
    )
    return (
        log.group_by("live_fight_id", "round")
        .agg(
            start_ts=pl.col("ts").filter(pl.col("type") == "round_start").min(),
            end_ts=pl.col("ts").filter(pl.col("type") == "round_end").max(),
        )
        .sort("live_fight_id", "round")
    )


ACTIONS = ("takedown", "takedown_attempt", "knockdown", "submission_attempt", "reversal")


def parse_actions(root: Path) -> pl.DataFrame:
    """What the tracking log records inside the rounds, besides their starts and ends:
    takedowns and attempts at them, knockdowns, submission attempts and reversals.

    Each has the fighter who did it and the clock when it happened (`RoundTime`, the time
    left). The clock is kept as seconds gone: the wall-clock timestamp is when it was
    entered at cageside, sometimes a minute later.
    """
    rows = []
    for path in sorted((root / "events").glob("*.json.gz")):
        for entry in _load(path).get("FightCard") or []:
            for action in entry.get("FightNightTracking") or []:
                if action.get("Type") not in ACTIONS or not action.get("RoundNumber"):
                    continue
                left = _clock(action.get("RoundTime") or "")
                rows.append(
                    {
                        "live_fight_id": entry["FightId"],
                        "action_id": action.get("ActionId"),
                        "fighter_id": action.get("FighterId"),
                        "type": action["Type"],
                        "round": action["RoundNumber"],
                        "elapsed_s": None if left is None else 300 - left,
                        "ts": _ts(action.get("Timestamp")),
                    }
                )
    return (
        pl.DataFrame(
            rows,
            schema={
                "live_fight_id": pl.Int64,
                "action_id": pl.Int64,
                "fighter_id": pl.Int64,
                "type": pl.String,
                "round": pl.Int32,
                "elapsed_s": pl.Int32,
                "ts": pl.Datetime("us", "UTC"),
            },
        )
        .unique(maintain_order=True)
        .sort("live_fight_id", "round", "elapsed_s", "action_id", nulls_last=True)
    )


def link_to_fights(fights: pl.DataFrame, live_fights: pl.DataFrame) -> pl.DataFrame:
    """Match feed fights to ufcstats fights by fighter pair and date (within two days).

    Returns one row per matched fight: fight_id, live_fight_id, and whether fighter A
    is the red corner in the feed.
    """
    keys = [
        pair_key(red, blue)
        for red, blue in zip(live_fights["red_name"], live_fights["blue_name"], strict=True)
    ]
    red_keys = [normalise_name(name) for name in live_fights["red_name"]]
    live = live_fights.select(
        "live_fight_id",
        live_date=pl.col("event_start_ts").dt.date(),
        pair_key=pl.Series(keys, dtype=pl.String),
        red_key=pl.Series(red_keys, dtype=pl.String),
    )
    a_keys = [normalise_name(name) for name in fights["fighter_a"]]
    return (
        fights.select(
            "fight_id", "event_date", "pair_key", a_key=pl.Series(a_keys, dtype=pl.String)
        )
        .join(live, on="pair_key", how="inner")
        .with_columns(gap=(pl.col("live_date") - pl.col("event_date")).dt.total_days().abs())
        .filter(pl.col("gap") <= 2)
        .sort("gap")
        .unique(subset="fight_id", keep="first")
        .unique(subset="live_fight_id", keep="first")
        .select("fight_id", "live_fight_id", a_is_red=pl.col("a_key") == pl.col("red_key"))
        .sort("fight_id")
    )
