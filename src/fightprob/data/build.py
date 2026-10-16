"""Build the processed fight, round and odds tables from the pinned raw files."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fightprob.data.odds import attach_prior, load_odds
from fightprob.data.ufc_live import link_to_fights, parse_actions, parse_live, parse_round_times
from fightprob.data.ufc_stats import load_fights, load_rounds
from fightprob.markets.market_map import fights_frame
from fightprob.markets.prior import link_kalshi, prefight_prices
from fightprob.markets.tape import load_markets, load_trades

WINNER_SERIES = "KXUFCFIGHT"


def attach_kalshi_prior(
    fights: pl.DataFrame, round_times: pl.DataFrame, kalshi_dir: Path, out_dir: Path
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Add `kalshi_prior_a` to the fights and write the fight-to-market link table.

    The price is read before each fight's first bell, so `round_times` must cover it.
    """
    events = pl.read_parquet(kalshi_dir / "events" / f"{WINNER_SERIES}.parquet")
    kalshi_fights = fights_frame(events, load_markets(kalshi_dir, WINNER_SERIES))
    links = link_kalshi(fights, kalshi_fights)
    prices = prefight_prices(links, round_times, load_trades(kalshi_dir, WINNER_SERIES))
    prices.write_parquet(out_dir / "kalshi_fights.parquet")
    with_prior = fights.join(prices.select("fight_id", "kalshi_prior_a"), on="fight_id", how="left")
    return with_prior, {
        "kalshi_events": kalshi_fights.height,
        "kalshi_events_linked": links.height,
        "fights_with_kalshi_prior": prices["kalshi_prior_a"].is_not_null().sum(),
    }


def build_live_tables(
    live_dir: Path, fights: pl.DataFrame, out_dir: Path
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Write judges' round scores and position-time statistics, oriented to fighter A/B.

    Also returns the wall-clock round times.
    """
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
    round_times = (
        parse_round_times(live_dir)
        .join(links, on="live_fight_id")
        .select("fight_id", "round", "start_ts", "end_ts")
        .sort("fight_id", "round")
    )
    corner = (
        pl.when(pl.col("fighter_id") == pl.col("red_id"))
        .then(pl.lit("red"))
        .when(pl.col("fighter_id") == pl.col("blue_id"))
        .then(pl.lit("blue"))
    )
    actions = (
        parse_actions(live_dir)
        .join(
            live_fights.select("live_fight_id", "fight_id", "red_id", "blue_id", "a_is_red"),
            on="live_fight_id",
        )
        .with_columns(corner=corner)
        .with_columns(
            side=pl.when(pl.col("corner").is_null())
            .then(None)
            .when((pl.col("corner") == "red") == pl.col("a_is_red"))
            .then(pl.lit("a"))
            .otherwise(pl.lit("b"))
        )
        .select("fight_id", "round", "elapsed_s", "type", "corner", "side", "ts")
    )
    judge_rounds.write_parquet(out_dir / "judge_rounds.parquet")
    actions.write_parquet(out_dir / "actions.parquet")
    position_rounds.write_parquet(out_dir / "position_rounds.parquet")
    live_fights.write_parquet(out_dir / "live_fights.parquet")
    round_times.write_parquet(out_dir / "round_times.parquet")

    decisions = fights.filter(
        (pl.col("method_class") == "decision") & pl.col("modern_format")
    ).select("fight_id")
    scored = judge_rounds.select("fight_id").unique()
    return round_times, {
        "live_fights_crawled": tables["live_fights"].height,
        "live_fights_linked": links.height,
        "fights_with_judge_round_scores": scored.height,
        "judge_round_scores": judge_rounds.height,
        "decisions_with_round_scores": decisions.join(scored, on="fight_id", how="semi").height,
        "decisions_total": decisions.height,
        "fights_with_position_stats": position_rounds["fight_id"].n_unique(),
        "fights_with_round_times": round_times["fight_id"].n_unique(),
        "logged_actions": actions.height,
    }


def build_tables(raw_dir: Path, out_dir: Path, kalshi_dir: Path | None = None) -> dict[str, object]:
    """Write the processed tables and return headline counts.

    `prior_a` is the vig-free sportsbook probability and `kalshi_prior_a` the pre-fight
    Kalshi price; `prior` is the first of the two that exists.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    odds = load_odds(raw_dir / "odds")
    fights = attach_prior(load_fights(raw_dir / "ufcstats"), odds)
    live_dir = raw_dir / "ufc_live"
    round_times: pl.DataFrame | None = None
    live_summary: dict[str, object] = {}
    if (live_dir / "fights").is_dir():
        round_times, live_summary = build_live_tables(live_dir, fights, out_dir)
    kalshi_summary: dict[str, object] = {}
    if kalshi_dir is not None and (kalshi_dir / "events" / f"{WINNER_SERIES}.parquet").exists():
        if round_times is None:
            raise FileNotFoundError(f"{live_dir}: the Kalshi prior needs the live feed's bells")
        fights, kalshi_summary = attach_kalshi_prior(fights, round_times, kalshi_dir, out_dir)
    else:
        fights = fights.with_columns(kalshi_prior_a=pl.lit(None, dtype=pl.Float64))
    fights = fights.with_columns(prior=pl.coalesce("prior_a", "kalshi_prior_a"))
    rounds = load_rounds(raw_dir / "ufcstats", fights)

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
        **kalshi_summary,
        "usable_fights_with_any_prior": usable["prior"].is_not_null().sum(),
        **live_summary,
    }
