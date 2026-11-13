"""Backfill Polymarket's public trade prints for fight winner markets to Parquet.

Layout under the output directory:

    fights.parquet
    trades/{slug}.parquet

Files written before November 2026 came from the first version of the data API, which
served only about the 10,000 most recent trades of a market. Those cover the fight itself;
for the busiest of those markets, early pre-fight trading is missing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.data.names import char_dice
from fightprob.markets.matching import match_fights
from fightprob.markets.polymarket import PolymarketFight, PolymarketPublic
from fightprob.markets.units import COUNT_SCALE, PRICE_SCALE

Json = dict[str, Any]

TRADE_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "slug": pl.String,
    "ts": pl.Datetime("us", "UTC"),  # Polymarket reports whole seconds
    "outcome_index": pl.Int8,  # 0 is the market's first listed fighter
    "taker_bought": pl.Boolean,  # False when the taker sold that outcome
    "price_e4": pl.Int32,
    "size_e2": pl.Int64,
}


def trades_frame(slug: str, raw: Iterable[Json]) -> pl.DataFrame:
    rows = [
        {
            "slug": slug,
            "ts": datetime.fromtimestamp(int(t["timestamp"]), UTC),
            "outcome_index": int(t["outcome_index"]),
            "taker_bought": t["side"] == "BUY",
            "price_e4": round(float(t["price"]) * PRICE_SCALE),
            "size_e2": int(
                (Decimal(str(t["size"])) * COUNT_SCALE).to_integral_value(rounding=ROUND_FLOOR)
            ),
        }
        for t in raw
        if t["outcome_index"] in (0, 1)  # 999 marks a fill the API could not tie to an outcome
    ]
    return pl.DataFrame(rows, schema=TRADE_SCHEMA).sort("ts")


def fights_frame(fights: Iterable[PolymarketFight]) -> pl.DataFrame:
    rows = [{k: v for k, v in asdict(fight).items() if k != "rules"} for fight in fights]
    return pl.DataFrame(rows, infer_schema_length=None).sort("event_date", "slug")


def backfill(
    client: PolymarketPublic,
    out_dir: Path,
    *,
    limit: int | None = None,
    refresh: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[int, int]:
    """Save every closed fight's trades. Returns (fights written, trades written)."""
    fights = sorted(client.fights(closed=True), key=lambda f: f.event_date, reverse=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    fights_frame(fights).write_parquet(out_dir / "fights.parquet")
    written = trades = 0
    for fight in fights[:limit]:
        path = out_dir / "trades" / f"{fight.slug}.parquet"
        if path.exists() and not refresh:
            continue
        frame = trades_frame(fight.slug, client.trades(fight.condition_id))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        frame.write_parquet(tmp)
        tmp.replace(path)
        written += 1
        trades += frame.height
        log(f"{fight.slug}: {frame.height} trades")
    return written, trades


def load_trades(out_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(out_dir / "trades" / "*.parquet")


EXACT_MATCHES = ("full_name", "last_name")
LINK_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "fight_id": pl.String,
    "slug": pl.String,
    "match": pl.String,
    "first_is_a": pl.Boolean,
    "fee_rate": pl.Float64,
}


def link_fights(fights: pl.DataFrame, polymarket_fights: pl.DataFrame) -> pl.DataFrame:
    """Match Polymarket winner markets to fights; say which outcome is fighter A.

    Only identical full names or identical family names within two days are accepted.
    The orientation scores both whole assignments of the two outcomes to the two
    fighters, and a fight where they tie is left out: judging one name alone can pick
    the wrong fighter when the two share a family name.
    """
    columns = ("fighter_a", "fighter_b", "event_date")
    seekers = list(polymarket_fights.select("slug", "fee_rate", *columns).iter_rows(named=True))
    pool = list(fights.select("fight_id", *columns).iter_rows(named=True))
    matched = match_fights(seekers, pool, seeker_id="slug", pool_id="fight_id")
    listed = {row["slug"]: row for row in seekers}
    rows = []
    for slug, (fight, how) in sorted(matched.items()):
        market = listed[slug]
        straight = char_dice(market["fighter_a"], fight["fighter_a"]) + char_dice(
            market["fighter_b"], fight["fighter_b"]
        )
        crossed = char_dice(market["fighter_a"], fight["fighter_b"]) + char_dice(
            market["fighter_b"], fight["fighter_a"]
        )
        if how not in EXACT_MATCHES or straight == crossed:
            continue
        rows.append(
            {
                "fight_id": fight["fight_id"],
                "slug": slug,
                "match": how,
                "first_is_a": straight > crossed,
                "fee_rate": market["fee_rate"],
            }
        )
    return pl.DataFrame(rows, schema=LINK_SCHEMA).sort("fight_id")
