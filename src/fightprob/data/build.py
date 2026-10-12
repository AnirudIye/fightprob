"""Build the processed fight, round and odds tables from the pinned raw files."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fightprob.data.odds import attach_prior, load_odds
from fightprob.data.ufc_stats import load_fights, load_rounds


def build_tables(raw_dir: Path, out_dir: Path) -> dict[str, object]:
    """Write fights.parquet, rounds.parquet and odds.parquet; return headline counts."""
    odds = load_odds(raw_dir / "odds")
    fights = attach_prior(load_fights(raw_dir / "ufcstats"), odds)
    rounds = load_rounds(raw_dir / "ufcstats", fights)

    out_dir.mkdir(parents=True, exist_ok=True)
    fights.write_parquet(out_dir / "fights.parquet")
    rounds.write_parquet(out_dir / "rounds.parquet")
    odds.write_parquet(out_dir / "odds.parquet")

    decided = fights.filter(pl.col("outcome").is_in(["a", "b"]))
    usable = decided.filter(pl.col("modern_format"))
    odds_era = usable.filter(pl.col("event_date") >= odds["event_date"].min())
    return {
        "fights": fights.height,
        "first_event": str(fights["event_date"].min()),
        "last_event": str(fights["event_date"].max()),
        "fights_with_winner": decided.height,
        "usable_fights": usable.height,  # a winner, and today's five-minute-round format
        "by_method": dict(usable["method_class"].value_counts(sort=True).iter_rows()),
        "fighter_round_rows": rounds.height,
        "fights_with_round_stats": rounds["fight_id"].n_unique(),
        # A fight still in progress after round k is a checkpoint for k = 1 .. end_round - 1.
        "round_break_checkpoints": int((usable["end_round"] - 1).sum()),
        "usable_fights_with_odds": usable["prior_a"].is_not_null().sum(),
        "odds_era_usable_fights": odds_era.height,
        "odds_era_with_odds": odds_era["prior_a"].is_not_null().sum(),
    }
