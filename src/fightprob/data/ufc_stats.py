"""Tidy tables from the ufcstats.com scrape: one row per fight, one per fighter-round.

Fighter A is whoever ufcstats lists first. For older events that is always the winner,
so listing order must never be used as a feature; models mirror every fight instead.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fightprob.data.names import pair_key

# "15 of 22" columns -> (landed, attempted)
_OF_COLUMNS = {
    "SIG.STR.": "sig",
    "TOTAL STR.": "total",
    "TD": "td",
    "HEAD": "head",
    "BODY": "body",
    "LEG": "leg",
    "DISTANCE": "distance",
    "CLINCH": "clinch",
    "GROUND": "ground",
}
_COUNT_COLUMNS = {"KD": "kd", "SUB.ATT": "sub_att", "REV.": "rev"}

_OUTCOMES = {"W/L": "a", "L/W": "b", "D/D": "draw", "NC/NC": "nc"}


def _read(path: Path) -> pl.DataFrame:
    """Read every column as text, trimmed, with runs of whitespace collapsed."""
    frame = pl.read_csv(path, infer_schema=False)
    return frame.with_columns(pl.all().str.strip_chars().str.replace_all(r"\s+", " "))


def _clock_seconds(column: str) -> pl.Expr:
    parts = pl.col(column).str.extract_groups(r"^(\d+):(\d\d)$")
    minutes = parts.struct.field("1").cast(pl.Int32)
    seconds = parts.struct.field("2").cast(pl.Int32)
    return minutes * 60 + seconds


def load_fights(raw_dir: Path) -> pl.DataFrame:
    results = _read(raw_dir / "ufc_fight_results.csv")
    events = _read(raw_dir / "ufc_event_details.csv").select(
        "EVENT", event_date=pl.col("DATE").str.to_date("%B %d, %Y")
    )
    names = pl.col("BOUT").str.split_exact(" vs. ", 1)
    fights = (
        # The inner join drops events that upstream has since renamed: their fights
        # stay in the results file under both the old and the new event name.
        results.join(events, on="EVENT", how="inner")
        .filter(pl.struct("EVENT", "BOUT").is_unique())  # one event lists a bout twice
        .select(
            fight_id=pl.col("URL").str.extract(r"/fight-details/([0-9a-f]+)$"),
            event=pl.col("EVENT"),
            event_date=pl.col("event_date"),
            bout=pl.col("BOUT"),
            fighter_a=names.struct.field("field_0"),
            fighter_b=names.struct.field("field_1"),
            outcome=pl.col("OUTCOME").replace_strict(_OUTCOMES, default=None),
            method=pl.col("METHOD"),
            method_class=pl.when(pl.col("METHOD").str.starts_with("Decision"))
            .then(pl.lit("decision"))
            .when(pl.col("METHOD").is_in(["KO/TKO", "TKO - Doctor's Stoppage"]))
            .then(pl.lit("ko_tko"))
            .when(pl.col("METHOD") == "Submission")
            .then(pl.lit("submission"))
            .otherwise(pl.lit("other")),
            end_round=pl.col("ROUND").cast(pl.Int32),
            end_time_s=_clock_seconds("TIME"),
            scheduled_rounds=pl.col("TIME FORMAT").str.extract(r"^(\d+) Rnd \(").cast(pl.Int32),
            # Today's format: every round five minutes, no overtime.
            modern_format=pl.col("TIME FORMAT").str.contains(r"^\d Rnd \(5(-5)*\)$"),
            weight_class=pl.col("WEIGHTCLASS"),
            title_bout=pl.col("WEIGHTCLASS").str.contains("Title"),
            referee=pl.col("REFEREE"),
        )
    )
    if fights["fight_id"].null_count() or fights["fight_id"].is_duplicated().any():
        raise ValueError("fight ids must be present and unique")
    keys = [pair_key(a, b) for a, b in zip(fights["fighter_a"], fights["fighter_b"], strict=True)]
    return fights.with_columns(pair_key=pl.Series(keys, dtype=pl.String)).sort(
        "event_date", "fight_id"
    )


def load_rounds(raw_dir: Path, fights: pl.DataFrame) -> pl.DataFrame:
    """One row per fighter per round, with the fighter labelled side "a" or "b"."""
    stats = _read(raw_dir / "ufc_fight_stats.csv").filter(pl.col("ROUND").is_not_null())
    joined = stats.join(
        fights.select("fight_id", "fighter_a", "fighter_b", EVENT="event", BOUT="bout"),
        on=["EVENT", "BOUT"],
        how="inner",
    )
    landed_attempted = []
    for column, name in _OF_COLUMNS.items():
        parts = pl.col(column).str.extract_groups(r"^(\d+) of (\d+)$")
        landed_attempted += [
            parts.struct.field("1").cast(pl.Int32).alias(f"{name}_landed"),
            parts.struct.field("2").cast(pl.Int32).alias(f"{name}_att"),
        ]
    position = pl.int_range(pl.len()).over("fight_id", "ROUND")
    side = (
        # Match by name; where the stats page spells a name differently, use row order.
        pl.when(pl.col("FIGHTER") == pl.col("fighter_a"))
        .then(pl.lit("a"))
        .when(pl.col("FIGHTER") == pl.col("fighter_b"))
        .then(pl.lit("b"))
        .when(position == 0)
        .then(pl.lit("a"))
        .otherwise(pl.lit("b"))
    )
    # Some counts are written as "0.0", so go through float.
    counts = [
        pl.col(column).cast(pl.Float64).cast(pl.Int32).alias(name)
        for column, name in _COUNT_COLUMNS.items()
    ]
    return joined.select(
        "fight_id",
        pl.col("ROUND").str.extract(r"^Round (\d+)$").cast(pl.Int32).alias("round"),
        side.alias("side"),
        pl.col("FIGHTER").alias("fighter"),
        *counts,
        *landed_attempted,
        _clock_seconds("CTRL").alias("ctrl_s"),
    ).sort("fight_id", "round", "side")
