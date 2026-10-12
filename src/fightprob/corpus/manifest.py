"""Match listed YouTube uploads to fights and choose the video corpus.

The manifest holds video ids and fight ids only. Video is downloaded by the user and
never enters the repository.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.data.names import last_pair_key, normalise_name

Json = dict[str, Any]

MARKET_START = date(2025, 5, 10)  # first UFC card with Kalshi fight markets
MIN_DURATION_S = 180
MAX_DURATION_S = 2700

_FULL_FIGHT = re.compile(r"full fight|free fight|pelea gratis|pelea completa", re.IGNORECASE)
_COMPILATION = re.compile(r"marathon|marat[oó]n|top \d+|highlights|#shorts", re.IGNORECASE)
_VS = re.compile(r"\s+vs\.?\s+", re.IGNORECASE)
_REMATCH = re.compile(r"\s+(\d|ii|iii)$", re.IGNORECASE)
_ROMAN = {"ii": 2, "iii": 3}


@dataclass(frozen=True)
class ParsedTitle:
    name_a: str
    name_b: str
    meeting: int | None  # 2 for "A vs B 2"


def parse_title(title: str) -> ParsedTitle | None:
    """Pull the two fighter names out of a full-fight upload title.

    Event tags such as "UFC 324" or "#UFC302" are ignored on purpose: they usually name
    the upcoming card the upload promotes, not the card the fight took place on.
    """
    if not _FULL_FIGHT.search(title) or _COMPILATION.search(title):
        return None
    for segment in re.split(r"\s*[|:]\s*", title):
        parts = _VS.split(segment.strip())
        if len(parts) != 2:
            continue
        name_a, name_b = parts[0].strip(), parts[1].strip()
        meeting = None
        rematch = _REMATCH.search(name_b)
        if rematch:
            token = rematch[1].lower()
            meeting = _ROMAN.get(token) or int(token)
            name_b = name_b[: rematch.start()].strip()
        if name_a and name_b:
            return ParsedTitle(name_a, name_b, meeting)
    return None


def _fight_seconds(fight: Json) -> int:
    """Fighting time from the opening bell to the finish, excluding breaks."""
    return int((fight["end_round"] - 1) * 300 + fight["end_time_s"])


def _plausible(fight: Json, duration_s: int) -> bool:
    """A full-fight upload is at least as long as the fight, and not hugely longer."""
    fought = _fight_seconds(fight)
    breaks = int(fight["end_round"] - 1) * 60
    return fought * 0.95 <= duration_s <= fought + breaks + 900


def _pick(candidates: list[Json], parsed: ParsedTitle, duration_s: int) -> Json | None:
    """Choose the one fight a title refers to, or None when it stays ambiguous."""
    if parsed.meeting is not None:
        ordered = sorted(candidates, key=lambda c: c["event_date"])
        return ordered[parsed.meeting - 1] if len(ordered) >= parsed.meeting else None
    plausible = [c for c in candidates if _plausible(c, duration_s)]
    return plausible[0] if len(plausible) == 1 else None


def match_listings(listings: list[Json], fights: pl.DataFrame) -> pl.DataFrame:
    """One row per fight with its best matching full-fight upload."""
    by_full: dict[str, list[Json]] = {}
    by_last: dict[str, list[Json]] = {}
    for fight in fights.iter_rows(named=True):
        by_full.setdefault(fight["pair_key"], []).append(fight)
        by_last.setdefault(last_pair_key(fight["fighter_a"], fight["fighter_b"]), []).append(fight)

    rows = []
    for video in listings:
        duration = video.get("duration")
        if duration is None or not MIN_DURATION_S <= duration <= MAX_DURATION_S:
            continue
        parsed = parse_title(video["title"])
        if parsed is None:
            continue
        full_key = "|".join(sorted((normalise_name(parsed.name_a), normalise_name(parsed.name_b))))
        if full_key in by_full:
            candidates, how = by_full[full_key], "full_name"
        else:
            candidates = by_last.get(last_pair_key(parsed.name_a, parsed.name_b), [])
            how = "last_name"
        picked = _pick(candidates, parsed, int(duration))
        if picked is None or not _plausible(picked, int(duration)):
            continue
        rows.append(
            {
                "fight_id": picked["fight_id"],
                "video_id": video["id"],
                "language": video["language"],
                "duration_s": int(duration),
                "match": how,
                "title": video["title"],
            }
        )
    matched = pl.DataFrame(
        rows,
        schema={
            "fight_id": pl.String,
            "video_id": pl.String,
            "language": pl.String,
            "duration_s": pl.Int32,
            "match": pl.String,
            "title": pl.String,
        },
    )
    # One video per fight: English commentary first (captions are used as weak labels),
    # then a full-name match, then the longer upload.
    return (
        matched.sort(
            pl.col("language") != "en", pl.col("match") != "full_name", -pl.col("duration_s")
        )
        .unique(subset="fight_id", keep="first", maintain_order=True)
        .join(
            fights.select(
                "fight_id",
                "event_date",
                "fighter_a",
                "fighter_b",
                "method_class",
                "end_round",
                "scheduled_rounds",
            ),
            on="fight_id",
        )
        .sort("event_date", "fight_id")
    )


def select_corpus(matched: pl.DataFrame, fights: pl.DataFrame, target: int = 300) -> pl.DataFrame:
    """Every market-era fight, plus older fights balanced between decisions and finishes.

    Free uploads over-represent finishes, so decisions are taken first, up to half of
    the training tier. Within each group the most recent fights are preferred, because
    their broadcast style is closest to the market-era test fights.
    """
    usable = fights.filter(pl.col("outcome").is_in(["a", "b"]) & pl.col("modern_format")).select(
        "fight_id"
    )
    pool = matched.join(usable, on="fight_id", how="semi").with_columns(
        tier=pl.when(pl.col("event_date") >= MARKET_START)
        .then(pl.lit("backtest"))
        .otherwise(pl.lit("train")),
        is_decision=pl.col("method_class") == "decision",
    )
    backtest = pool.filter(pl.col("tier") == "backtest")
    train = pool.filter(pl.col("tier") == "train").sort("event_date", descending=True)
    budget = max(target - backtest.height, 0)
    decisions = train.filter(pl.col("is_decision")).head(budget // 2)
    finishes = train.filter(~pl.col("is_decision")).head(budget - decisions.height)
    return (
        pl.concat([backtest, decisions, finishes])
        .drop("is_decision")
        .sort("tier", "event_date", "fight_id")
    )


def read_listings(path: Path) -> list[Json]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
