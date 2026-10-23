"""The vision check on the paper trader: what the video saw in a round, against the feed.

At a round break the model reads the feed's statistics for the round. A buy the model wants
goes ahead only if the video agrees with the feed about the round: its clinch and ground
seconds within the video's normal error of the feed's, and the round not ending with the
fight on the ground. Clinch and ground are the two states the video measures; the feed's
distance is what is left of the round. Every buy rule bets on the fight lasting (a decision
win, the distance, not ending before a round), so a round that ended in a grappling exchange,
as in the late submissions of 17 October, holds all of them back.

The two thresholds were fixed on 22 October from the 30 development fights, before any trade
was scored with them: about the 95th percentile of the video's single-round error there
(36.5 s), and two thirds of the round's last minute.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.video import clock, position
from fightprob.video.poses import Poses

Json = dict[str, Any]

TOLERANCE_S = 35.0
LATE_GROUND_S = 40.0
# A video that saw too little cannot vouch for a round: at least this share of its time
# covered by looks, and at least this share of the looks with a fighter in view.
MIN_COVERED = 0.8
MIN_SEEN = 0.5
# The feed's names for the seconds of a round in each state.
FEED_TIMES = {"distance": "DistanceTime", "clinch": "ClinchTime", "ground": "GroundTime"}


def _seconds(value: object) -> int | None:
    if isinstance(value, int | float):
        return int(value)
    minutes, _, seconds = str(value or "").partition(":")
    return int(minutes) * 60 + int(seconds) if minutes.isdigit() and seconds.isdigit() else None


def feed_seconds(page: Json, number: int) -> Json | None:
    """The feed's seconds at distance, in the clinch and on the ground in round `number`
    (the same for both fighters), or None until the feed has them."""
    for fighter in page.get("RoundStats") or []:
        for entry in fighter.get("Rounds") or []:
            if entry.get("RoundNumber") != number:
                continue
            seconds = {name: _seconds(entry.get(key)) for name, key in FEED_TIMES.items()}
            if all(value is not None for value in seconds.values()) and any(seconds.values()):
                return {f"{name}_s": float(value or 0) for name, value in seconds.items()}
    return None  # not posted, or still all zero


def check(feed: Json | None, seen: Json | None) -> Json:
    """Whether a buy may go ahead after this round, and why: `allows`, `why`, and the gaps
    (video minus feed, in seconds) that decided it."""
    if feed is None:
        return {"allows": False, "why": "no feed seconds"}
    if seen is None:
        return {"allows": False, "why": "no video"}
    covered, shown = seen.get("covered", 1.0), seen.get("seen_share", 1.0)
    if covered < MIN_COVERED or shown < MIN_SEEN:
        return {"allows": False, "why": "video unclear", "covered": covered, "seen_share": shown}
    gaps = {f"{name}_gap_s": seen[f"{name}_s"] - feed[f"{name}_s"] for name in ("clinch", "ground")}
    agrees = all(abs(gap) <= TOLERANCE_S for gap in gaps.values())
    late = seen.get("late_ground_s")
    ended_down = late is not None and late >= LATE_GROUND_S
    why = "video agrees" if agrees else "video and feed disagree"
    if agrees and ended_down:
        why = "round ended on the ground"
    return {
        **gaps,
        "late_ground_s": late,
        "agrees": agrees,
        "ended_down": ended_down,
        "allows": agrees and not ended_down,
        "why": why,
    }


def stored(derived: Path, manifest: Path, live_fights: Path) -> Callable[[Json, int], Json | None]:
    """The video's summary of a round from the stored poses, for a fight of the card (by the
    feed's fight id), or None when the fight has no video, or a clock that cannot be trusted
    (against the record, or read over too little of a round)."""
    to_fight = dict(
        pl.read_parquet(live_fights)
        .drop_nulls("fight_id")
        .select(pl.col("live_fight_id").cast(pl.Int64), "fight_id")
        .iter_rows()
    )
    to_video = dict(pl.read_csv(manifest).select("fight_id", "video_id").iter_rows())
    cache: dict[int, pl.DataFrame | None] = {}

    def summary(live_fight_id: int) -> pl.DataFrame | None:
        video = to_video.get(to_fight.get(live_fight_id))
        folder = derived / str(video)
        if video is None or not (folder / "poses.npz").exists():
            return None
        notes = json.loads((folder / "clock.json").read_text())
        spans = clock.load_rounds(folder / "clock.json")
        if not notes.get("agrees") or clock.poorly_read(spans):
            return None
        return position.round_summary(Poses.load(folder / "poses.npz"), clock.round_lengths(spans))

    def seen(fight: Json, number: int) -> Json | None:
        key = int(fight["live_fight_id"])
        if key not in cache:
            cache[key] = summary(key)
        table = cache[key]
        if table is None:
            return None
        rows = table.filter(pl.col("round") == number)
        return rows.row(0, named=True) if rows.height else None

    return seen
