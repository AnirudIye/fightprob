"""Match the same fight across sources that spell and order names differently."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from fightprob.data.names import char_dice, last_pair_key, pair_key

Json = dict[str, Any]

MAX_DATE_GAP_DAYS = 2
FUZZY_MIN_SCORE = 0.8
FUZZY_MIN_LEAD = 0.1


def _pair(row: Json) -> str:
    return f"{row['fighter_a']} {row['fighter_b']}"


def match_fights(
    seekers: list[Json],
    pool: list[Json],
    *,
    seeker_id: str,
    pool_id: str,
    max_gap_days: int = MAX_DATE_GAP_DAYS,
) -> dict[str, tuple[Json, str]]:
    """Pair each seeker row with at most one pool row describing the same fight.

    Every row needs `fighter_a`, `fighter_b` and `event_date`. Candidates are pool rows
    within `max_gap_days` of the seeker's date. Three passes, each over what the
    previous one left: identical full names, identical family names, then letter
    overlap of both names (for reordered or respelled names), accepted only when it is
    high and clearly ahead of the next-best candidate. Returns seeker id -> (pool row,
    name of the pass that matched).
    """
    by_date: dict[date, list[Json]] = {}
    for row in pool:
        by_date.setdefault(row["event_date"], []).append(row)

    def candidates(seeker: Json, taken: set[Any]) -> list[Json]:
        nearby = [
            row
            for offset in range(-max_gap_days, max_gap_days + 1)
            for row in by_date.get(seeker["event_date"] + timedelta(days=offset), [])
        ]
        return [row for row in nearby if row[pool_id] not in taken]

    def by_full_name(seeker: Json, options: list[Json]) -> Json | None:
        key = pair_key(seeker["fighter_a"], seeker["fighter_b"])
        hits = [row for row in options if pair_key(row["fighter_a"], row["fighter_b"]) == key]
        return hits[0] if len(hits) == 1 else None

    def by_last_name(seeker: Json, options: list[Json]) -> Json | None:
        key = last_pair_key(seeker["fighter_a"], seeker["fighter_b"])
        hits = [r for r in options if last_pair_key(r["fighter_a"], r["fighter_b"]) == key]
        return hits[0] if len(hits) == 1 else None

    def by_letters(seeker: Json, options: list[Json]) -> Json | None:
        scored = sorted(
            ((char_dice(_pair(seeker), _pair(row)), row) for row in options), key=lambda s: -s[0]
        )
        if not scored or scored[0][0] < FUZZY_MIN_SCORE:
            return None
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        return scored[0][1] if scored[0][0] - runner_up >= FUZZY_MIN_LEAD else None

    taken: set[Any] = set()
    matched: dict[str, tuple[Json, str]] = {}
    passes = (("full_name", by_full_name), ("last_name", by_last_name), ("letters", by_letters))
    for label, matcher in passes:
        for seeker in seekers:
            if seeker[seeker_id] in matched:
                continue
            hit = matcher(seeker, candidates(seeker, taken))
            if hit is not None:
                matched[seeker[seeker_id]] = (hit, label)
                taken.add(hit[pool_id])
    return matched


def same_fighter(name: str, fighter_a: str, fighter_b: str) -> bool:
    """True when `name` is fighter A rather than fighter B, judged by letter overlap."""
    return char_dice(name, fighter_a) >= char_dice(name, fighter_b)
