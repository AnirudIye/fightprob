"""A self-contained page of the model beside Kalshi and Polymarket on past fights.

Everything shown is computed here and written into the page as JSON: each fight's prices
on both venues from half an hour before the first bell to just after the end, the model's
probability at the start and at every round break, the paper bets the model would have
made, and summaries over all fights. The page needs no server and loads nothing.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.eval.metrics import accuracy, log_loss
from fightprob.eval.patterns import result

Json = dict[str, Any]

STEP_S = 15  # prices are volume-weighted over steps of this many seconds
BEFORE = timedelta(minutes=30)  # the price path starts this long before the first bell
AFTER = timedelta(minutes=5)  # and ends this long after the last round
TEMPLATE = Path(__file__).parent / "dashboard.html"
VENUES = ("kalshi", "polymarket")


def fight_windows(fights: pl.DataFrame, round_times: pl.DataFrame) -> pl.DataFrame:
    """Each fight's first bell and the stretch of time its price path covers."""
    span = round_times.group_by("fight_id").agg(
        bell_ts=pl.col("start_ts").min(), last_ts=pl.max_horizontal("start_ts", "end_ts").max()
    )
    return (
        fights.select("fight_id")
        .join(span, on="fight_id")
        .with_columns(from_ts=pl.col("bell_ts") - BEFORE, to_ts=pl.col("last_ts") + AFTER)
    )


def price_paths(prints: pl.DataFrame, windows: pl.DataFrame, step_s: int = STEP_S) -> pl.DataFrame:
    """Volume-weighted price on fighter A in each step of each fight's window.

    `offset_s` is the start of the step in seconds from the first bell. A step without a
    trade has no row: the page draws the last price across it.
    """
    inside = prints.join(windows, on="fight_id").filter(
        (pl.col("ts") >= pl.col("from_ts")) & (pl.col("ts") <= pl.col("to_ts"))
    )
    seconds = (pl.col("ts") - pl.col("bell_ts")).dt.total_seconds()
    return (
        inside.with_columns(offset_s=(seconds // step_s * step_s).cast(pl.Int64))
        .group_by("fight_id", "offset_s")
        .agg(
            price=(pl.col("price_a_e4") * pl.col("size_e2")).sum() / pl.col("size_e2").sum() / 1e4,
            trades=pl.len(),
        )
        .sort("fight_id", "offset_s")
    )


def scores(timed: pl.DataFrame, columns: dict[str, str]) -> list[Json]:
    """Accuracy and log-loss of each named column on the checkpoints where all are priced."""
    both = timed.drop_nulls(list(columns.values()))
    return [
        {
            "label": label,
            "checkpoints": both.height,
            "fights": both["fight_id"].n_unique(),
            "accuracy": both.select(accuracy(column)).item(),
            "log_loss": both.select(log_loss(column)).item(),
        }
        for label, column in columns.items()
    ]


def scores_by_round(timed: pl.DataFrame, columns: dict[str, str]) -> list[Json]:
    both = timed.drop_nulls(list(columns.values()))
    rows = []
    for (after_round,), part in both.group_by("after_round", maintain_order=True):
        rows.append(
            {
                "after_round": after_round,
                "checkpoints": part.height,
                **{
                    label: part.select(accuracy(column)).item() for label, column in columns.items()
                },
            }
        )
    return sorted(rows, key=lambda row: row["after_round"])


def calibration(timed: pl.DataFrame, column: str, edges: Sequence[float]) -> list[Json]:
    """How often the side a probability favours wins, by how strongly it favours it.

    Probabilities are turned towards their favourite (0.3 on A is 0.7 on B), so each bin
    holds the favourite's probability and the favourite's win rate. Exactly 0.5 is left out.
    """
    favoured = (
        timed.drop_nulls([column])
        .filter(pl.col(column) != 0.5)
        .select(
            p=pl.max_horizontal(pl.col(column), 1 - pl.col(column)),
            won=(pl.col(column) > 0.5) == pl.col("a_won"),
        )
    )
    rows = []
    for low, high in zip(edges, edges[1:], strict=False):
        part = favoured.filter((pl.col("p") >= low) & (pl.col("p") < high))
        if part.height:
            rows.append(
                {
                    "low": low,
                    "high": high,
                    "predicted": part["p"].mean(),
                    "observed": part["won"].mean(),
                    "count": part.height,
                }
            )
    return rows


def bet_summary(placed: pl.DataFrame) -> Json:
    """The paper bets' totals with an interval, and the running profit in time order."""
    if placed.height == 0:
        return {"bets": 0, "running": []}
    totals = result(placed)
    ordered = placed.sort("ts").with_columns(running=pl.col("pnl").cum_sum())
    return {
        **{key: _plain(value) for key, value in totals.items()},
        "running": [
            [int(row["ts"].timestamp()), round(row["running"], 2)]
            for row in ordered.select("ts", "running").iter_rows(named=True)
        ],
    }


def _plain(value: Any) -> Any:
    """JSON-ready: NaN and infinities become null, dates become text."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 6)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _clean(value: Any) -> Any:
    """The payload with every NaN or infinity, however deep, turned into null."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(item) for item in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _three(value: float | None) -> float | None:
    return None if value is None or math.isnan(value) else round(value, 3)


def fight_entries(
    fights: pl.DataFrame,
    round_times: pl.DataFrame,
    holdout: pl.DataFrame,
    timed: pl.DataFrame,
    paths: dict[str, pl.DataFrame],
    bets: dict[str, pl.DataFrame],
    offset_s: int,
    video: dict[str, list[Json]] | None = None,
) -> list[Json]:
    """One entry per fight for the page, newest first. `video` holds, for fights with a
    processed video, per-round figures read off it."""
    windows = fight_windows(fights, round_times)
    bells = dict(windows.select("fight_id", "bell_ts").iter_rows())
    rounds: dict[str, list[list[int]]] = {}
    for row in round_times.sort("fight_id", "round").iter_rows(named=True):
        bell = bells.get(row["fight_id"])
        if bell is None or row["start_ts"] is None:
            continue
        end = row["end_ts"] or row["start_ts"]
        rounds.setdefault(row["fight_id"], []).append(
            [int((row["start_ts"] - bell).total_seconds()), int((end - bell).total_seconds())]
        )
    by_path = {
        venue: {
            fight: [
                [offset, round(price, 3)]
                for offset, price in part.select("offset_s", "price").rows()
            ]
            for (fight,), part in path.group_by("fight_id")
        }
        for venue, path in paths.items()
    }
    model = {
        fight: part.sort("after_round")
        for (fight,), part in holdout.select("fight_id", "after_round", "p_stack").group_by(
            "fight_id"
        )
    }
    priced = {(row["fight_id"], row["after_round"]): row for row in timed.iter_rows(named=True)}
    placed = {
        venue: {fight: part for (fight,), part in frame.group_by("fight_id")}
        for venue, frame in bets.items()
        if frame.height
    }
    entries = []
    for fight in fights.sort("event_date", "fight_id", descending=True).iter_rows(named=True):
        fight_id = fight["fight_id"]
        bell = bells.get(fight_id)
        if bell is None:
            continue
        checkpoints = []
        for row in model.get(fight_id, pl.DataFrame()).iter_rows(named=True):
            number = row["after_round"]
            ends = rounds.get(fight_id, [])
            market = priced.get((fight_id, number), {})
            checkpoints.append(
                {
                    "after_round": number,
                    "at_s": ends[number - 1][1] if len(ends) >= number else None,
                    "model": _three(row["p_stack"]),
                    **{venue: _three(market.get(f"p_{venue}_{offset_s:+d}s")) for venue in VENUES},
                }
            )
        fight_bets = []
        for venue in VENUES:
            part = placed.get(venue, {}).get(fight_id)
            if part is None:
                continue
            for row in part.sort("after_round").iter_rows(named=True):
                fight_bets.append(
                    {
                        "venue": venue,
                        "after_round": row["after_round"],
                        "at_s": int((row["ts"] - bell).total_seconds()),
                        "side": row["side"],
                        "price": _three(row["far_price"]),
                        "model": _three(row["p_model"]),
                        "cost": round(row["cost"], 2),
                        "pnl": round(row["pnl"], 2),
                    }
                )
        entries.append(
            {
                "id": fight_id,
                "date": fight["event_date"].isoformat(),
                "event": fight["event"],
                "a": fight["fighter_a"],
                "b": fight["fighter_b"],
                "outcome": fight["outcome"],
                "method": fight["method"],
                "end_round": fight["end_round"],
                "end_time_s": fight["end_time_s"],
                "scheduled": fight["scheduled_rounds"],
                "prior": _three(fight["prior"]),
                "bell": int(bell.timestamp()),
                "rounds": rounds.get(fight_id, []),
                "paths": {venue: by_path[venue].get(fight_id, []) for venue in paths},
                "checkpoints": checkpoints,
                "bets": fight_bets,
                "video": (video or {}).get(fight_id, []),
            }
        )
    return entries


def video_rounds(
    moves: pl.DataFrame, split: pl.DataFrame, live: pl.DataFrame
) -> dict[str, list[Json]]:
    """Per fight, the per-round figures of `video moves`, turned from corners to fighters A/B."""
    joined = (
        moves.join(split.select(fight="video_id", fight_id="fight_id"), on="fight")
        .join(live.select("fight_id", "a_is_red"), on="fight_id")
        .sort("fight_id", "round")
    )
    out: dict[str, list[Json]] = {}
    for row in joined.iter_rows(named=True):
        a, b = ("red", "blue") if row["a_is_red"] else ("blue", "red")
        out.setdefault(row["fight_id"], []).append(
            {
                "round": row["round"],
                **{
                    f"{key}_{side}": _three(row[f"{corner}_{key}"])
                    for side, corner in (("a", a), ("b", b))
                    for key in ("forward", "top_s", "control_s")
                },
            }
        )
    return out


def render(payload: Json, template: Path = TEMPLATE) -> str:
    """The page, with the payload written into it."""
    page = template.read_text(encoding="utf-8")
    data = json.dumps(
        _clean(payload), separators=(",", ":"), default=_plain, allow_nan=False
    ).replace("</", "<\\/")
    marker = "/*__DATA__*/null"
    if marker not in page:
        raise ValueError(f"{template} has no {marker} to fill")
    return page.replace(marker, data)


def made_at() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
