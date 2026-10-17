"""Paper trading on the model during a card: UFC's live feed in, Kalshi's books read, and
simulated buys written to a file.

Nothing here can place an order. Kalshi is read through the public client, which has no
account and no order endpoints, and every "order" is a line in `orders.jsonl`.

The trigger is the recorder's log (`fightprob feed watch`), so the feed's event page is read
by one program only. When a round's end is logged and 30 s have passed without the fight
being over, as in the backtests (`eval distance`, `eval rounds`, `eval method`), the fight's
own page is read for the round statistics, the model is run on them, and the order books
of the fight's contracts are read. Three rules, fixed before the card from those backtests,
each buying where the model is at least `GAP` above the price:

- "decision": a fighter's "by decision" outcome (`KXUFCMOV`), at the fighter's chance of a
  decision win;
- "distance": "goes the distance" (`KXUFCDISTANCE`), at the chance the fight reaches the
  judges;
- "lasts": No on "ends before round k" (`KXUFCROUNDS`, k at least two rounds ahead), at the
  chance that it does not.

A buy takes the displayed asks cheapest first, up to the model's probability less `GAP`, and
spends at most `CAP` dollars on a contract at one round break, paying Kalshi's taker fee.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.data.names import pair_key
from fightprob.eval import distance as dist
from fightprob.eval import method as mv
from fightprob.eval import rounds as rnd
from fightprob.eval.checkpoints import STAT_COLUMNS
from fightprob.markets.books import Level, kalshi_buy_ladder
from fightprob.markets.fees import TAKER_RATE_E4, quadratic_fee_e4
from fightprob.markets.prior import link_kalshi
from fightprob.markets.units import COUNT_SCALE, PRICE_SCALE
from fightprob.models.winner import WinnerModels, predict

Json = dict[str, Any]

GAP = 0.10
CAP = 500.0
FEED_STATS = {
    "kd": "Knockdowns",
    "sig_landed": "SigStrikesLanded",
    "sig_att": "SigStrikesAttempted",
    "total_landed": "TotalStrikesLanded",
    "total_att": "TotalStrikesAttempted",
    "td_landed": "TakedownsLanded",
    "td_att": "TakedownsAttempted",
    "sub_att": "SubmissionsAttempted",
    "rev": "Reversals",
    "ctrl_s": "ControlTime",
    "head_landed": "SigHeadStrikesLanded",
    "body_landed": "SigBodyStrikesLanded",
    "leg_landed": "SigLegStrikesLanded",
    "distance_landed": "SigDistanceStrikesLanded",
    "clinch_landed": "SigClinchStrikesLanded",
    "ground_landed": "SigGroundStrikesLanded",
}
OVER = {"fight_over", "fight_complete", "results"}
# A round logged as ending with more than this left on the clock was a finish.
EARLY_S = 5


def _seconds(value: object) -> int | None:
    if isinstance(value, int | float):
        return int(value)
    match = re.fullmatch(r"(\d+):(\d\d)", str(value or ""))
    return int(match[1]) * 60 + int(match[2]) if match else None


def _when(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def read_lines(path: Path) -> list[Json]:
    """A JSONL file's rows; a line cut short by a crash is skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _name(fighter: Json) -> str:
    name = fighter.get("Name") or {}
    return " ".join(part for part in (name.get("FirstName"), name.get("LastName")) if part)


def card(event: Json) -> pl.DataFrame:
    """The event's fights, fighter A being the red corner: `fight_id` (the feed's fight id
    as text), `live_fight_id`, `event_date`, names, fighter ids and scheduled rounds."""
    start = _when(event.get("StartTime"))
    rows = []
    for fight in event.get("FightCard") or []:
        corners = {f.get("Corner"): f for f in fight.get("Fighters") or []}
        if set(corners) != {"Red", "Blue"}:
            continue
        red, blue = corners["Red"], corners["Blue"]
        rows.append(
            {
                "fight_id": str(fight["FightId"]),
                "live_fight_id": int(fight["FightId"]),
                "event_date": start.date() if start else None,
                "fighter_a": _name(red),
                "fighter_b": _name(blue),
                "a_id": red.get("FighterId"),
                "b_id": blue.get("FighterId"),
                "scheduled_rounds": (fight.get("RuleSet") or {}).get("PossibleRounds"),
                "pair_key": pair_key(_name(red), _name(blue)),
            }
        )
    schema = {
        "fight_id": pl.String, "live_fight_id": pl.Int64, "event_date": pl.Date,
        "fighter_a": pl.String, "fighter_b": pl.String, "a_id": pl.Int64, "b_id": pl.Int64,
        "scheduled_rounds": pl.Int32, "pair_key": pl.String,
    }  # fmt: skip
    return pl.DataFrame(rows, schema=schema)


def contracts(
    fights: pl.DataFrame, winners: pl.DataFrame, markets: dict[str, pl.DataFrame]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The card's Kalshi winner markets (`link_kalshi`, ticker_a being the red corner's) and
    the contracts the rules trade: `fight_id`, `rule`, `ticker`, `side`, `fighter`, `k`.

    `winners` lists the winner events (`event_ticker`, `event_date`, `fighter_a`,
    `fighter_b`, `ticker_a`, `ticker_b`, `close_ts`); `markets` maps each prop series to
    its markets (`ticker`, `event_ticker`)."""
    links = link_kalshi(fights, winners)
    schema = {"fight_id": pl.String, "rule": pl.String, "ticker": pl.String, "side": pl.String,
              "fighter": pl.String, "k": pl.Int32}  # fmt: skip
    parts = [pl.DataFrame(schema=schema)]
    if mv.SERIES in markets:
        decisions = mv.link_markets(markets[mv.SERIES], links).filter(
            pl.col("method") == "decision"
        )
        parts.append(
            decisions.select(
                "fight_id",
                "ticker",
                "fighter",
                rule=pl.lit("decision"),
                side=pl.lit("yes"),
                k=pl.lit(None, dtype=pl.Int32),
            )  # fmt: skip
        )
    if dist.SERIES in markets:
        parts.append(
            dist.link_markets(markets[dist.SERIES], links).select(
                "fight_id",
                "ticker",
                rule=pl.lit("distance"),
                side=pl.lit("yes"),
                fighter=pl.lit(None, dtype=pl.String),
                k=pl.lit(None, dtype=pl.Int32),
            )  # fmt: skip
        )
    if rnd.SERIES in markets:
        parts.append(
            rnd.link_markets(markets[rnd.SERIES], links).select(
                "fight_id",
                "ticker",
                "k",
                rule=pl.lit("lasts"),
                side=pl.lit("no"),
                fighter=pl.lit(None, dtype=pl.String),
            )  # fmt: skip
        )
    table = pl.concat([part.select(list(schema)) for part in parts], how="vertical_relaxed")
    return links, table.sort("fight_id", "rule", "fighter", "k", nulls_last=True)


def round_rows(fight: Json, fight_id: str, a_id: int) -> pl.DataFrame:
    """The model's per-round statistics (the columns of `rounds.parquet`) from a fight's
    `RoundStats` in the live feed; side "a" is the fighter with id `a_id`."""
    rows = []
    for fighter in fight.get("RoundStats") or []:
        side = "a" if fighter.get("FighterId") == a_id else "b"
        for entry in fighter.get("Rounds") or []:
            row: Json = {"fight_id": fight_id, "round": entry.get("RoundNumber"), "side": side}
            for name, key in FEED_STATS.items():
                row[name] = _seconds(entry.get(key)) if name == "ctrl_s" else entry.get(key)
            rows.append(row)
    schema = {"fight_id": pl.String, "round": pl.Int32, "side": pl.String}
    schema |= {name: pl.Int32 for name in STAT_COLUMNS}
    return pl.DataFrame(rows, schema=schema).drop_nulls("round").sort("round", "side")


def has_round(rounds: pl.DataFrame, number: int) -> bool:
    """Whether both fighters' statistics for round `number` are there."""
    return rounds.filter(pl.col("round") == number)["side"].n_unique() == 2


def fight_frame(
    fight_id: str, event_date: date, scheduled: int, prior: float | None
) -> pl.DataFrame:
    """One fight in the shape `models.winner.predict` reads. The result is not known, so the
    fight is entered as one fighter A wins after the last round, which keeps every round
    break as a checkpoint and is never read as an outcome."""
    return pl.DataFrame(
        {
            "fight_id": [fight_id], "event_date": [event_date], "outcome": ["a"],
            "method_class": ["decision"], "end_round": [scheduled + 1],
            "scheduled_rounds": [scheduled], "modern_format": [True], "prior": [prior],
        },
        schema={
            "fight_id": pl.String, "event_date": pl.Date, "outcome": pl.String,
            "method_class": pl.String, "end_round": pl.Int32, "scheduled_rounds": pl.Int32,
            "modern_format": pl.Boolean, "prior": pl.Float64,
        },
    )  # fmt: skip


def chances(models: WinnerModels, fight: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    """Per completed round: the model's `p_sim` (A wins), `p_distance`, `p_decision`, each
    fighter's decision and finish chances, and `ends_before_<k>`. Only breaks before the
    last round count: after it the fight goes to the cards. Empty when there is nothing to
    run the model on (no completed round, or no pre-fight price)."""
    rounds = rounds.filter(pl.col("round") < fight["scheduled_rounds"][0])
    if rounds.height == 0 or fight["prior"][0] is None:
        return pl.DataFrame()
    predicted = predict(models, fight, rounds).select(
        "fight_id", "after_round", "p_sim", "p_distance", "p_decision"
    )
    risks = rnd.finish_risks(models, fight, rounds).drop("event_date")
    return mv.leg_chances(predicted).join(risks, on=["fight_id", "after_round"])


def ladders(book: Json) -> dict[str, list[Level]]:
    """The prices at which yes and no can be bought in one market, cheapest first: yes
    against the resting no bids, no against the resting yes bids."""
    bids = book.get("orderbook_fp") or {}
    return {
        "yes": kalshi_buy_ladder({"orderbook_fp": {"no_dollars": bids.get("no_dollars")}}, {}),
        "no": kalshi_buy_ladder({"orderbook_fp": {"no_dollars": bids.get("yes_dollars")}}, {}),
    }


@dataclass(frozen=True)
class Fill:
    contracts: float
    paid: float
    fee: float


def take(ladder: list[Level], limit: float, cap: float) -> Fill:
    """Buy the asks at no more than `limit`, cheapest first, until `cap` dollars are spent;
    the taker fee is charged on each level."""
    contracts = paid = fee = 0.0
    for level in ladder:
        price = level.price_e4 / PRICE_SCALE
        if price > limit + 1e-9 or paid >= cap:
            break
        count_e2 = min(level.size_e2, int((cap - paid) / price * COUNT_SCALE))
        if count_e2 <= 0:
            break
        contracts += count_e2 / COUNT_SCALE
        paid += price * count_e2 / COUNT_SCALE
        fee += quadratic_fee_e4(TAKER_RATE_E4, level.price_e4, count_e2) / PRICE_SCALE
    return Fill(contracts, paid, fee)


def model_for(contract: Json, chance: Json) -> float | None:
    """The model's probability that the contract's bought side pays."""
    if contract["rule"] == "decision":
        value = chance[f"decision_{contract['fighter']}"]
    elif contract["rule"] == "distance":
        value = chance["p_distance"]
    else:
        before = chance.get(f"ends_before_{contract['k']}")
        value = None if before is None else 1 - before
    return None if value is None else float(value)


def decide(
    chance: Json, after_round: int, offered: list[Json], books: dict[str, Json], *,
    gap: float = GAP, cap: float = CAP,
) -> list[Json]:  # fmt: skip
    """One row per open contract of the fight: the model, the best ask, and what the rule
    bought (nothing when the ask is not far enough below the model)."""
    rows = []
    for contract in offered:
        if contract["rule"] == "lasts" and contract["k"] < after_round + 2:
            continue  # decided at this break, or already
        model = model_for(contract, chance)
        if model is None or contract["ticker"] not in books:
            continue
        ladder = ladders(books[contract["ticker"]])[contract["side"]]
        fill = take(ladder, model - gap, cap)
        rows.append(
            {
                **{
                    key: contract[key]
                    for key in ("fight_id", "rule", "ticker", "side", "fighter", "k")
                },
                "after_round": after_round,
                "model": model,
                "limit": model - gap,
                "best_ask": ladder[0].price_e4 / PRICE_SCALE if ladder else None,
                "best_size": ladder[0].size_e2 / COUNT_SCALE if ladder else None,
                "contracts": fill.contracts,
                "paid": fill.paid,
                "fee": fill.fee,
            }
        )
    return rows


class Recording:
    """The recorder's log (`changes.jsonl`, `polls.jsonl`), read as it grows. Lines time-
    stamped after `now` are held back, so a recording made up in advance (the rehearsal)
    is revealed no faster than a live one."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.entries: dict[tuple[int, str], Json] = {}
        self._offset = 0
        self._held: list[Json] = []
        self._final_at: datetime | None = None
        self._cache: dict[int, Json] = {}  # per fight, cleared whenever the log changes

    def _read(self, name: str, offset: int) -> tuple[list[Json], int]:
        path = self.folder / name
        if not path.exists():
            return [], offset
        with path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read()
        end = chunk.rfind(b"\n") + 1  # a line still being written waits for the next read
        rows = []
        for line in chunk[:end].decode("utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows, offset + end

    def update(self, now: datetime) -> None:
        rows, self._offset = self._read("changes.jsonl", self._offset)
        self._held += rows
        due = [row for row in self._held if datetime.fromisoformat(row["seen_ts"]) <= now]
        self._held = [row for row in self._held if datetime.fromisoformat(row["seen_ts"]) > now]
        if due:
            self._cache.clear()
        for row in due:
            key = (int(row["fight_id"]), str(row["key"]))
            if row["change"] == "removed":
                self.entries.pop(key, None)
            else:
                self.entries[key] = row["action"]
        if self._final_at is None:
            polls, _ = self._read("polls.jsonl", 0)
            final = [p for p in polls if p.get("event_status") == "Final"]
            self._final_at = _when(final[0]["received_ts"]) if final else None

    def final(self, now: datetime) -> bool:
        return self._final_at is not None and self._final_at <= now

    def fight(self, live_fight_id: int) -> Json:
        """`bells` (round -> logged end), `first_bell` (round 1's logged start) and `over`:
        a result or the end of the fight is logged, or a round ended with time left."""
        if live_fight_id in self._cache:
            return self._cache[live_fight_id]
        actions = [a for (fight, _), a in self.entries.items() if fight == live_fight_id]
        bells = {
            int(a["RoundNumber"]): datetime.fromisoformat(a["Timestamp"])
            for a in actions
            if a.get("Type") == "round_end" and a.get("RoundNumber") and a.get("Timestamp")
        }
        starts = [
            datetime.fromisoformat(a["Timestamp"])
            for a in actions
            if a.get("Type") == "round_start" and a.get("RoundNumber") == 1 and a.get("Timestamp")
        ]
        over = any(
            a.get("Type") in OVER
            or str(a.get("Type", "")).startswith(("unofficial_", "official_"))
            or (a.get("Type") == "round_end" and (_seconds(a.get("RoundTime")) or 0) > EARLY_S)
            for a in actions
        )
        state = {"bells": bells, "first_bell": min(starts) if starts else None, "over": over}
        self._cache[live_fight_id] = state
        return state
