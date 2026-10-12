"""Build the processed fight, round and odds tables from the pinned raw files."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fightprob.data.odds import attach_prior, load_odds
from fightprob.data.ufc_live import link_to_fights, parse_live
from fightprob.data.ufc_stats import load_fights, load_rounds


def build_live_tables(live_dir: Path, fights: pl.DataFrame, out_dir: Path) -> dict[str, object]:
    """Write judges' round scores and position-time statistics, oriented to fighter A/B."""
    tables = parse_live(live_dir)
    links = link_to_fights(fights, tables["live_fights"])
    a_score = pl.when(pl.col("a_is_red")).then(pl.col("red_score")).otherwise(pl.col("blue_score"))
    b_score = pl.when(pl.col("a_is_red")).then(pl.col("blue_score")).otherwise(pl.col("red_score"))
    judge_rounds = (
        tables["judge_rounds"]
        .join(links, on="live_fight_id")
        .select("fight_id", "judge_id", "judge_name", "round", score_a=a_score, score_b=b_score)
        .sort("fight_id", "round", "judge_id")
    )
    side = pl.when(pl.col("a_is_red") == (pl.col("corner") == "red")).then(pl.lit("a"))
    position_rounds = (
        tables["live_rounds"]
        .join(links, on="live_fight_id")
        .with_columns(side=side.otherwise(pl.lit("b")), round=pl.col("round_number"))
        .drop("live_fight_id", "a_is_red", "corner", "round_number")
        .sort("fight_id", "round", "side")
    )
    live_fights = tables["live_fights"].join(links, on="live_fight_id")
    judge_rounds.write_parquet(out_dir / "judge_rounds.parquet")
    position_rounds.write_parquet(out_dir / "position_rounds.parquet")
    live_fights.write_parquet(out_dir / "live_fights.parquet")

    decisions = fights.filter(
        (pl.col("method_class") == "decision") & pl.col("modern_format")
    ).select("fight_id")
    scored = judge_rounds.select("fight_id").unique()
    return {
        "live_fights_crawled": tables["live_fights"].height,
        "live_fights_linked": links.height,
        "fights_with_judge_round_scores": scored.height,
        "judge_round_scores": judge_rounds.height,
        "decisions_with_round_scores": decisions.join(scored, on="fight_id", how="semi").height,
        "decisions_total": decisions.height,
        "fights_with_position_stats": position_rounds["fight_id"].n_unique(),
    }


def build_tables(raw_dir: Path, out_dir: Path) -> dict[str, object]:
    """Write fights.parquet, rounds.parquet and odds.parquet; return headline counts."""
    odds = load_odds(raw_dir / "odds")
    fights = attach_prior(load_fights(raw_dir / "ufcstats"), odds)
    rounds = load_rounds(raw_dir / "ufcstats", fights)

    out_dir.mkdir(parents=True, exist_ok=True)
    fights.write_parquet(out_dir / "fights.parquet")
    rounds.write_parquet(out_dir / "rounds.parquet")
    odds.write_parquet(out_dir / "odds.parquet")

    live_dir = raw_dir / "ufc_live"
    live_summary = (
        build_live_tables(live_dir, fights, out_dir) if (live_dir / "fights").is_dir() else {}
    )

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
        **live_summary,
    }
