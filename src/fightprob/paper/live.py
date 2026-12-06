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

With an in-round model (`models.inround.InRound`), a fourth rule acts on each knockdown the log
shows, once, as soon as it is seen: "knockdown" buys a fighter's winner contract (`KXUFCFIGHT`)
where the in-round model, moved from the last round-break reading by the round so far, is at
least `GAP` above the ask. It is off unless the model is given.

With a pot of its own (`Trader.winner_budget`), a fifth rule trades the fight-winner markets
(`KXUFCFIGHT`) at each round break, on the round-break model's stacked chance (`stacked`):
"winner" sells the yes contracts it holds of a fighter whose best bid is at least `GAP` above
the model, then buys a fighter's yes where the model is at least `GAP` above the ask. A sell is
written as Kalshi nets it: a no bought at 1 - bid, which settles against the yes held. The pot
holds back the card budget's share for the main card, and sells are not charged to it. It is
off unless the pot is given.

A buy takes the displayed asks cheapest first, up to the model's probability less `GAP`, and
spends at most `CAP` dollars on a contract at one round break, paying Kalshi's taker fee. With a
budget, everything bought on the card, fees included, stays within it: a buy is cut to what is
left, and once it is gone the signals are still written down but nothing more is bought. A
reserve keeps part of the budget for the main card: the other fights share the rest.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from fightprob.data.names import pair_key
from fightprob.eval import distance as dist
from fightprob.eval import method as mv
from fightprob.eval import rounds as rnd
from fightprob.eval.checkpoints import STAT_COLUMNS
from fightprob.markets.books import Level, kalshi_buy_ladder
from fightprob.markets.fees import TAKER_RATE_E4, quadratic_fee_e4
from fightprob.markets.prior import link_kalshi, prefight_prices
from fightprob.markets.units import COUNT_SCALE, PRICE_SCALE
from fightprob.models.inround import COUNTED, NO_KNOCKDOWN, ROUND_S
from fightprob.models.winner import STACK_WEIGHTS, WinnerModels, apply_stack, predict
from fightprob.paper.vision import check as vision_check
from fightprob.paper.vision import feed_seconds

Json = dict[str, Any]

GAP = 0.10
# No buy where the best ask is under this: a market that sure after a round usually knows
# something the statistics don't (often that UFC's feed is behind the fight).
FLOOR = 0.05
CAP = 500.0
# Kalshi's taker fee is 0.07 x price x (1 - price) a contract, so at most 7% of the price paid,
# plus up to a cent of rounding a price level; a buy is sized to leave room for it.
FEE_SHARE = 0.07
FEE_ROOM = 0.25
AFTER_BELL = timedelta(seconds=30)
# The break is a minute long: statistics not posted by then are too late to act on.
STATS_DEADLINE = timedelta(seconds=55)
# The vision check waits for the stream to show the round's end; streams run 38 to 60 s
# behind the cage, so it waits longer than the statistics do.
VISION_DEADLINE = timedelta(seconds=80)
RETRY = timedelta(seconds=3)
# A round break first noticed this long after its bell (a late start) is skipped.
TOO_LATE = timedelta(seconds=90)

CHECKPOINTS = "checkpoints.jsonl"
ORDERS = "orders.jsonl"
READS = "reads.jsonl"
KNOCKDOWNS = "knockdowns.jsonl"

# The feed's name for each statistic the model reads; strike locations are significant ones.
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


def _json(value: object) -> str:
    return value.isoformat() if isinstance(value, datetime | date) else str(value)


def finished(page: Json) -> bool:
    """Whether a fight's live page already shows a result."""
    result = page.get("Result") or {}
    return page.get("Status") == "Final" or bool(result.get("Method") or result.get("EndingRound"))


def _name(fighter: Json) -> str:
    name = fighter.get("Name") or {}
    return " ".join(part for part in (name.get("FirstName"), name.get("LastName")) if part)


def price_of_a(trades: pl.DataFrame, ticker_b: str) -> float | None:
    """Volume-weighted price of fighter A from winner-market trades; a trade in B's market at
    p is one on A at 1 - p."""
    if trades.height == 0:
        return None
    price = pl.col("yes_price_e4") / PRICE_SCALE
    flipped = pl.when(pl.col("ticker") == ticker_b).then(1 - price).otherwise(price)
    value = trades.select((flipped * pl.col("count_e2")).sum() / pl.col("count_e2").sum()).item()
    return None if value is None else float(value)


def card(event: Json) -> pl.DataFrame:
    """The event's fights, fighter A being the red corner: `fight_id` (the feed's fight id
    as text), `live_fight_id`, `event_date`, names, fighter ids, scheduled rounds, weight
    class and the card segment ("Main" for the main card)."""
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
                "weight_class": (fight.get("WeightClass") or {}).get("Description"),
                "pair_key": pair_key(_name(red), _name(blue)),
                "segment": fight.get("CardSegment"),
            }
        )
    schema = {
        "fight_id": pl.String, "live_fight_id": pl.Int64, "event_date": pl.Date,
        "fighter_a": pl.String, "fighter_b": pl.String, "a_id": pl.Int64, "b_id": pl.Int64,
        "scheduled_rounds": pl.Int32, "weight_class": pl.String, "pair_key": pl.String,
        "segment": pl.String,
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
    fight_id: str, event_date: date, scheduled: int, prior: float | None, weight_class: str | None
) -> pl.DataFrame:
    """One fight in the shape `models.winner.predict` reads. The result is not known, so the
    fight is entered as one fighter A wins after the last round, which keeps every round
    break as a checkpoint and is never read as an outcome. The weight class is the feed's
    description, which the model reads as it reads the fitted fights' classes."""
    return pl.DataFrame(
        {
            "fight_id": [fight_id], "event_date": [event_date], "outcome": ["a"],
            "method_class": ["decision"], "end_round": [scheduled + 1],
            "scheduled_rounds": [scheduled], "modern_format": [True], "prior": [prior],
            "weight_class": [weight_class],
        },
        schema={
            "fight_id": pl.String, "event_date": pl.Date, "outcome": pl.String,
            "method_class": pl.String, "end_round": pl.Int32, "scheduled_rounds": pl.Int32,
            "modern_format": pl.Boolean, "prior": pl.Float64, "weight_class": pl.String,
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


def stacked(models: WinnerModels, fight: pl.DataFrame, rounds: pl.DataFrame) -> float | None:
    """The round-break model's stacked chance that red wins after the last of `rounds`: the
    reading the in-round model starts from, as `eval inround` takes it."""
    scored = predict(models, fight, rounds)
    if scored.height == 0:
        return None
    return float(apply_stack(scored, np.array(STACK_WEIGHTS)).sort("after_round")["p_stack"][-1])


def knockdown_moment(
    fight: Json, actions: list[Json], knockdown: Json, now: datetime
) -> Json | None:
    """The in-round model's inputs when `knockdown` is acted on at `now`, counted from the
    entries seen as `models.inround.moments` counts them: each fighter's knockdowns, takedowns,
    submission attempts and reversals in the round, and the seconds since each one's last
    knockdown in it. Seconds gone are the knockdown's clock time plus the seconds since its
    timestamp. None when the knockdown has no clock time."""
    number = knockdown.get("RoundNumber")
    left, stamp = _seconds(knockdown.get("RoundTime")), _when(knockdown.get("Timestamp"))
    if left is None or stamp is None:
        return None
    gone = min(float(ROUND_S), ROUND_S - left + (now - stamp).total_seconds())
    sides = {fight["a_id"]: "a", fight["b_id"]: "b"}
    row: Json = {"fight_id": fight["fight_id"], "round": number, "elapsed_s": gone,
                 "scheduled_rounds": fight["scheduled_rounds"]}  # fmt: skip
    row |= {f"{short}_{side}": 0 for short in COUNTED.values() for side in "ab"}
    last: dict[str, int | None] = {"a": None, "b": None}
    for action in actions:
        side, short = sides.get(action.get("FighterId")), COUNTED.get(action.get("Type", ""))
        seconds = _seconds(action.get("RoundTime"))
        if action.get("RoundNumber") != number or side is None or short is None:
            continue
        if seconds is None or ROUND_S - seconds > gone:
            continue  # shortcut: an entry without a clock time is left out of the counts
        row[f"{short}_{side}"] += 1
        if short == "kd":
            last[side] = max(last[side] or 0, ROUND_S - seconds)
    for side, when in last.items():
        row[f"since_kd_{side}"] = NO_KNOCKDOWN if when is None else gone - when
    return row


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


def take(ladder: list[Level], limit: float, cap: float, most_e2: int | None = None) -> Fill:
    """Buy the asks at no more than `limit`, cheapest first, until `cap` dollars are spent (or
    `most_e2` hundredths of a contract are bought); the taker fee is charged on each level."""
    contracts = paid = fee = 0.0
    for level in ladder:
        price = level.price_e4 / PRICE_SCALE
        if price > limit + 1e-9 or paid >= cap:
            break
        count_e2 = min(level.size_e2, int((cap - paid) / price * COUNT_SCALE))
        if most_e2 is not None:
            count_e2 = min(count_e2, most_e2)
            most_e2 -= count_e2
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
    elif contract["rule"] in ("knockdown", "winner"):
        value = chance[f"win_{contract['fighter']}"]
        value = 1 - value if contract["side"] == "no" else value  # the winner rule's sell
    elif contract["rule"] == "distance":
        value = chance["p_distance"]
    else:
        before = chance.get(f"ends_before_{contract['k']}")
        value = None if before is None else 1 - before
    return None if value is None else float(value)


def decide(
    chance: Json, after_round: int, offered: list[Json], books: dict[str, Json], *,
    gap: float = GAP, cap: float = CAP, budget: float | None = None, blocked: str | None = None,
    most_e2: int | None = None, floor: float = FLOOR,
) -> list[Json]:  # fmt: skip
    """One row per open contract of the fight: the model, the best ask, and what the rule
    bought (nothing when the ask is not far enough below the model). `budget`, when given,
    is what may still be spent on the card, fees included: each buy is cut to fit it.
    `blocked`, when given, is why nothing may be bought at this break (the vision check).
    `most_e2`, when given, is the most a buy may take, in hundredths of a contract.
    A buy whose best ask is under `floor` is skipped; the winner rule's sells are not."""
    rows = []
    left = budget
    for contract in offered:
        if contract["rule"] == "lasts" and contract["k"] < after_round + 2:
            continue  # decided at this break, or already
        model = model_for(contract, chance)
        if model is None or contract["ticker"] not in books:
            continue
        ladder = ladders(books[contract["ticker"]])[contract["side"]]
        allowed = cap if left is None else min(cap, max(0.0, left - FEE_ROOM) / (1 + FEE_SHARE))
        allowed = 0.0 if blocked else allowed
        sell = contract["rule"] in ("winner", "knockdown") and contract["side"] == "no"
        cheap = not sell and bool(ladder) and ladder[0].price_e4 < round(floor * PRICE_SCALE)
        allowed = 0.0 if cheap else allowed
        fill = take(ladder, model - gap, allowed, most_e2) if allowed > 0 else Fill(0.0, 0.0, 0.0)
        before = left
        if left is not None:
            left -= fill.paid + fill.fee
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
                "budget_left": before,
                **({"blocked": blocked} if blocked else {}),
                **({"skipped": "below floor"} if cheap else {}),
            }
        )
    return rows


def pot_left(budget: float, spent: float, reserve: float, prelims: float, main: bool) -> float:
    """What a pot may still spend on a fight: its budget less what it has spent and, off the
    main card, no more than its budget less the main card's reserve and the prelims' spending."""
    left = budget - spent
    if reserve and not main:
        left = min(left, budget - reserve - prelims)
    return max(0.0, left)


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
        state = {"bells": bells, "first_bell": min(starts) if starts else None, "over": over,
                 "actions": actions}  # fmt: skip
        self._cache[live_fight_id] = state
        return state


def due_reads(since_bell_s: float, done: frozenset[int], offsets: tuple[int, ...]) -> list[int]:
    """The settle-log offsets whose time has come and that have not been read, earliest first."""
    return sorted(offset for offset in offsets if offset <= since_bell_s and offset not in done)


def feed_behind(after_round: int, live: Json | None) -> str | None:
    """Why the feed is too far behind the fight to buy at this break, from an independent live
    clock (Kalshi's live data, from OpticOdds), or None. At the break after round k the fight
    should be between rounds or in round k + 1; round k + 2 or a finished fight means UFC's feed
    is at least a round behind, and the market has priced what the feed has not shown yet."""
    if not live:
        return None
    if live.get("status") in ("closed", "finished") or live.get("widget_status") == "finished":
        return "feed behind: the live clock has the fight over"
    current = live.get("current_round")
    if isinstance(current, int) and current >= after_round + 2:
        return f"feed behind: the live clock is in round {current}"
    return None


@dataclass
class Sources:
    """Where the trader reads from: the fight's live page by feed id, a market's order book
    by ticker, the winner market's trades between two times (for the pre-fight price), and an
    independent live clock by fight id (None when there is none)."""

    fight: Callable[[int], Json | None]
    book: Callable[[str], Json]
    trades: Callable[[list[str], datetime, datetime], pl.DataFrame]
    clock: Callable[[str], Json | None] = lambda _: None


@dataclass
class Trader:
    recording: Recording
    fights: pl.DataFrame
    links: pl.DataFrame
    offered: pl.DataFrame
    models: WinnerModels
    sources: Sources
    out: Path
    gap: float = GAP
    cap: float = CAP
    budget: float | None = None
    reserve_main: float = 0.0
    floor: float = FLOOR
    # The video's summary of a round of a fight (`paper.vision`); when set, a buy goes ahead
    # only if the video agrees with the feed about the round.
    vision: Callable[[Json, int], Json | None] | None = None
    log: Callable[[str], None] = print
    # Seconds after each bell at which the fight's page is read again and logged (`READS`), to
    # see when UFC's figures settle. These reads never feed a decision.
    settle_offsets: tuple[int, ...] = ()
    # The in-round model (`models.inround.InRound`); when set, knockdowns are acted on too.
    inround: Any = None
    # The winner rule's own pot for the card, apart from `budget`; when set, the rule is on.
    winner_budget: float | None = None
    knocked: set[tuple[str, str]] = field(default_factory=set)
    settled: dict[tuple[str, int], set[int]] = field(default_factory=dict)
    priors: dict[str, float | None] = field(default_factory=dict)
    done: dict[tuple[str, int], str] = field(default_factory=dict)
    retry_at: dict[tuple[str, int], datetime] = field(default_factory=dict)
    spent: float = 0.0
    spent_by_fight: dict[str, float] = field(default_factory=dict)
    winner_spent: float = 0.0
    winner_by_fight: dict[str, float] = field(default_factory=dict)
    # The winner rule's yes contracts held, by ticker, in hundredths of a contract.
    held_e2: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        self._traded_fights = set(self.offered["fight_id"].to_list())
        if self.winner_budget is not None:  # a fight with a winner market and no prop is traded
            self._traded_fights |= set(self.links["fight_id"].to_list())
        segments = self.fights["segment"] if "segment" in self.fights.columns else None
        self._main = (
            set(self.fights.filter(segments == "Main")["fight_id"].to_list())
            if segments is not None
            else set()
        )
        if self.reserve_main and not self._main:
            self.log("no fight is listed on the main card: nothing is held back for it")
            self.reserve_main = 0.0
        self.spent_by_fight = {}
        self.winner_spent, self.winner_by_fight, self.held_e2 = 0.0, {}, {}
        for row in read_lines(self.out / ORDERS):  # a restart keeps count
            if row.get("rule") == "winner":
                self._hold(row)
            elif row.get("contracts", 0) > 0:
                cost = row["paid"] + row["fee"]
                self.spent_by_fight[row["fight_id"]] = (
                    self.spent_by_fight.get(row["fight_id"], 0.0) + cost
                )
        self.spent = sum(self.spent_by_fight.values())
        for row in read_lines(self.out / CHECKPOINTS):  # a restart carries on
            self.done[(row["fight_id"], row["after_round"])] = row["status"]
            if row.get("prior") is not None:
                self.priors[row["fight_id"]] = row["prior"]
        for row in read_lines(self.out / KNOCKDOWNS):  # a restart acts on no knockdown twice
            self.knocked.add((row["fight_id"], row["key"]))
        for row in read_lines(self.out / READS):  # a restart reads no offset twice
            self.settled.setdefault((row["fight_id"], row["after_round"]), set()).add(
                row["offset_s"]
            )

    def _prelims_spent(self) -> float:
        return sum(cost for fight, cost in self.spent_by_fight.items() if fight not in self._main)

    def allowance(self, fight_id: str) -> float | None:
        """What a fight may still spend: the budget less what the card has spent and, outside
        the main card, no more than the budget less the main card's reserve allows."""
        if self.budget is None:
            return None
        main = fight_id in self._main
        return pot_left(self.budget, self.spent, self.reserve_main, self._prelims_spent(), main)

    def winner_allowance(self, fight_id: str) -> float:
        """What a fight may still spend from the winner rule's pot, which holds back the same
        share of itself for the main card as the card's budget does."""
        budget = self.winner_budget or 0.0
        reserve = budget * self.reserve_main / self.budget if self.budget else 0.0
        prelims = sum(cost for f, cost in self.winner_by_fight.items() if f not in self._main)
        return pot_left(budget, self.winner_spent, reserve, prelims, fight_id in self._main)

    def _hold(self, order: Json) -> None:
        """Count a winner order: a buy adds its contracts to those held and its cost, fee
        included, to the pot's spending; a sell takes its contracts away and is not charged."""
        count_e2, ticker = round(order["contracts"] * COUNT_SCALE), order["ticker"]
        if count_e2 <= 0:
            return
        if order["side"] == "no":
            self.held_e2[ticker] = self.held_e2.get(ticker, 0) - count_e2
            return
        self.held_e2[ticker] = self.held_e2.get(ticker, 0) + count_e2
        cost, fight_id = order["paid"] + order["fee"], order["fight_id"]
        self.winner_spent += cost
        self.winner_by_fight[fight_id] = self.winner_by_fight.get(fight_id, 0.0) + cost

    def _write(self, name: str, rows: list[Json]) -> None:
        with (self.out / name).open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, default=_json, separators=(",", ":")) + "\n")

    def _prior(self, fight_id: str, first_bell: datetime) -> float | None:
        """The red corner's Kalshi price, volume-weighted over the hour before five minutes
        ahead of the first bell, as the backtests read it (`prefight_prices`); over the day
        before that if the hour had no trades."""
        link = self.links.filter(pl.col("fight_id") == fight_id)
        if link.height == 0:
            return None
        cutoff = first_bell - timedelta(minutes=5)
        ticker_a, ticker_b = link["ticker_a"][0], link["ticker_b"][0]
        bell = pl.DataFrame(
            {"fight_id": [fight_id], "round": [1], "start_ts": [first_bell]},
            schema={"fight_id": pl.String, "round": pl.Int32, "start_ts": pl.Datetime("us", "UTC")},
        )
        hour = self.sources.trades([ticker_a, ticker_b], cutoff - timedelta(hours=1), cutoff)
        price = prefight_prices(link, bell, hour)["kalshi_prior_a"][0] if hour.height else None
        if price is None:
            day = self.sources.trades([ticker_a, ticker_b], cutoff - timedelta(hours=24), cutoff)
            price = price_of_a(day, ticker_b)
        return None if price is None else float(price)

    def step(self, now: datetime) -> bool:
        """Act on every round break that is due. True once the card is final and nothing
        is left to do."""
        self.recording.update(now)
        waiting = False
        for fight in self.fights.iter_rows(named=True):
            key_id = fight["fight_id"]
            if key_id not in self._traded_fights:
                continue  # no Kalshi contracts: nothing to trade
            state = self.recording.fight(fight["live_fight_id"])
            if key_id not in self.priors and state["first_bell"] is not None:
                try:
                    self.priors[key_id] = self._prior(key_id, state["first_bell"])
                except Exception as error:  # a failed read leaves the fight untraded, not the card
                    self.log(
                        f"{fight['fighter_a']} vs {fight['fighter_b']}: pre-fight price: {error!r}"
                    )
                    self.priors[key_id] = None
                shown = self.priors[key_id]
                self.log(
                    f"{fight['fighter_a']} vs {fight['fighter_b']}: first bell; pre-fight "
                    + (
                        "price unknown"
                        if shown is None
                        else f"price {shown:.2f} for the red corner"
                    )
                )
            for number, bell in sorted(state["bells"].items()):
                key = (key_id, number)
                if self.settle_offsets and bell is not None:
                    self._settle(fight, number, bell, state["over"], now)
                if key in self.done or bell is None or now < bell + AFTER_BELL:
                    waiting = waiting or key not in self.done
                    continue
                try:
                    status = self._checkpoint(fight, number, bell, state["over"], now)
                except Exception as error:  # one bad round break must not stop the card
                    self.log(f"{fight['fighter_a']} vs {fight['fighter_b']} R{number}: {error!r}")
                    failed = {"fight_id": key_id, "after_round": number, "bell_ts": bell,
                              "acted_ts": now, "fighter_a": fight["fighter_a"],
                              "fighter_b": fight["fighter_b"], "status": "error",
                              "error": repr(error)}  # fmt: skip
                    self._write(CHECKPOINTS, [failed])
                    status = "error"
                if status is None:
                    waiting = True
                else:
                    self.done[key] = status
            if self.inround is not None:
                self._knockdowns(fight, state, now)
        return self.recording.final(now) and not waiting

    def _spend(self, fight_id: str, orders: list[Json]) -> None:
        cost = sum(order["paid"] + order["fee"] for order in orders)
        self.spent += cost
        self.spent_by_fight[fight_id] = self.spent_by_fight.get(fight_id, 0.0) + cost

    def _knockdowns(self, fight: Json, state: Json, now: datetime) -> None:
        """Act once on every knockdown of the fight seen so far."""
        for action in state["actions"]:
            key = (fight["fight_id"], str(action.get("ActionId")))
            if action.get("Type") != "knockdown" or key in self.knocked:
                continue
            self.knocked.add(key)
            try:
                row = self._knockdown(fight, state, action, now)
            except Exception as error:  # one bad knockdown must not stop the card
                self.log(f"{fight['fighter_a']} vs {fight['fighter_b']} knockdown: {error!r}")
                row = {"status": "error", "error": repr(error)}
            base = {"fight_id": key[0], "key": key[1], "round": action.get("RoundNumber"),
                    "stamp_ts": action.get("Timestamp"), "acted_ts": now,
                    "fighter_a": fight["fighter_a"], "fighter_b": fight["fighter_b"]}  # fmt: skip
            self._write(KNOCKDOWNS, [{**base, **row}])

    def _knockdown(self, fight: Json, state: Json, action: Json, now: datetime) -> Json:
        """The in-round model's chance at a knockdown, and the winner contracts it buys."""
        number, stamp = int(action.get("RoundNumber") or 0), _when(action.get("Timestamp"))
        link = self.links.filter(pl.col("fight_id") == fight["fight_id"])
        prior = self.priors.get(fight["fight_id"])
        ended = any(
            a.get("Type") == "round_end" and a.get("RoundNumber") == number
            for a in state["actions"]
        )
        moment = knockdown_moment(fight, state["actions"], action, now)
        if stamp is None or now - stamp > TOO_LATE:
            return {"status": "too late"}
        if ended or state["over"]:
            return {"status": "round over"}
        if link.height == 0:
            return {"status": "no winner market"}
        if prior is None:
            return {"status": "no pre-fight price"}
        if moment is None:
            return {"status": "no clock time"}
        before = prior
        if number > 1:
            page = self.sources.fight(fight["live_fight_id"]) or {}
            if finished(page):
                return {"status": "fight over"}
            rounds = round_rows(page, fight["fight_id"], fight["a_id"])
            rounds = rounds.filter(pl.col("round") < number)
            if not all(has_round(rounds, r) for r in range(1, number)):
                return {"status": "statistics missing"}
            frame = fight_frame(
                fight["fight_id"], fight["event_date"], fight["scheduled_rounds"], prior,
                fight["weight_class"],
            )  # fmt: skip
            reading = stacked(self.models, frame, rounds)
            if reading is None:
                return {"status": "no model output"}
            before = reading
        q = min(max(before, 1e-4), 1 - 1e-4)  # as `models.inround.with_base` takes log-odds
        moment["z_before"] = float(np.log(q / (1 - q)))
        chance = float(self.inround.predict(pl.DataFrame([moment]))[0])
        offered = [
            {"fight_id": fight["fight_id"], "rule": "knockdown", "side": "yes", "fighter": side,
             "ticker": link[f"ticker_{side}"][0], "k": None}
            for side in "ab"
        ]  # fmt: skip
        books = {contract["ticker"]: self.sources.book(contract["ticker"]) for contract in offered}
        orders = decide(
            {"win_a": chance, "win_b": 1 - chance}, number - 1, offered, books,
            gap=self.gap, floor=self.floor, cap=self.cap, budget=self.allowance(fight["fight_id"]),
        )  # fmt: skip
        self._spend(fight["fight_id"], orders)
        self._write(ORDERS, [{**order, "acted_ts": now, "knockdown": str(action.get("ActionId"))}
                             for order in orders])  # fmt: skip
        self.log(
            f"{fight['fighter_a']} vs {fight['fighter_b']} R{number} knockdown "
            f"(+{(now - stamp).total_seconds():.0f} s): red wins {chance:.2f}; "
            + ", ".join(
                f"{o['fighter']} ask {o['best_ask']} bought {o['contracts']:.0f}" for o in orders
            )
        )
        return {"status": "traded", "model": chance, "inputs": moment,
                "bought": sum(order["contracts"] > 0 for order in orders)}  # fmt: skip

    def _settle(self, fight: Json, number: int, bell: datetime, over: bool, now: datetime) -> None:
        """Log a fight's statistics again at each settle offset after a bell."""
        read = self.settled.setdefault((fight["fight_id"], number), set())
        due = due_reads((now - bell).total_seconds(), frozenset(read), self.settle_offsets)
        if not due:
            return
        read.update(due)
        if over or number >= fight["scheduled_rounds"]:
            return
        try:
            page = self.sources.fight(fight["live_fight_id"]) or {}
        except Exception as error:  # an extra read that fails must not stop the card
            self.log(f"{fight['fighter_a']} vs {fight['fighter_b']} R{number}: {error!r}")
            return
        if finished(page):
            read.update(self.settle_offsets)
            return
        rounds = round_rows(page, fight["fight_id"], fight["a_id"])
        # A read that serves several offsets (the trader was held up) is logged under the latest.
        row = {
            "fight_id": fight["fight_id"],
            "after_round": number,
            "offset_s": due[-1],
            "read_ts": now,
            "statistics": rounds.filter(pl.col("round") <= number).to_dicts(),
        }
        self._write(READS, [row])

    def _checkpoint(
        self, fight: Json, number: int, bell: datetime, over: bool, now: datetime
    ) -> str | None:
        """Act on one round break; None means come back later."""
        key = (fight["fight_id"], number)
        base: Json = {
            "fight_id": fight["fight_id"], "after_round": number, "bell_ts": bell,
            "acted_ts": now, "fighter_a": fight["fighter_a"], "fighter_b": fight["fighter_b"],
            "prior": self.priors.get(fight["fight_id"]),
        }  # fmt: skip
        if over or number >= fight["scheduled_rounds"]:
            return "fight over" if over else "last round"
        if base["prior"] is None:
            self._write(CHECKPOINTS, [{**base, "status": "no pre-fight price"}])
            return "no pre-fight price"
        if key not in self.retry_at and now - bell > TOO_LATE:
            self._write(CHECKPOINTS, [{**base, "status": "missed"}])
            return "missed"
        if key in self.retry_at and now < self.retry_at[key]:
            return None
        page = self.sources.fight(fight["live_fight_id"]) or {}
        if finished(page):
            return "fight over"
        rounds = round_rows(page, fight["fight_id"], fight["a_id"])
        rounds = rounds.filter(pl.col("round") <= number)
        if not all(has_round(rounds, r) for r in range(1, number + 1)):
            if now - bell < STATS_DEADLINE:
                self.retry_at[key] = now + RETRY
                return None
            self._write(CHECKPOINTS, [{**base, "status": "statistics late"}])
            self.log(f"{fight['fighter_a']} vs {fight['fighter_b']} R{number}: statistics late")
            return "statistics late"
        sight = None
        if self.vision is not None:
            seen = self.vision(fight, number)
            if seen is None and now - bell < VISION_DEADLINE:
                self.retry_at[key] = now + RETRY  # the stream runs behind the feed
                return None
            sight = vision_check(feed_seconds(page, number), seen)
        frame = fight_frame(
            fight["fight_id"],
            fight["event_date"],
            fight["scheduled_rounds"],
            base["prior"],
            fight["weight_class"],
        )
        chance = chances(self.models, frame, rounds)
        chance = chance.filter(pl.col("after_round") == number) if chance.height else chance
        if chance.height == 0:
            self._write(CHECKPOINTS, [{**base, "status": "no model output"}])
            return "no model output"
        row = chance.row(0, named=True)
        offered = self.offered.filter(pl.col("fight_id") == fight["fight_id"]).to_dicts()
        books = {}
        for contract in offered:
            if contract["rule"] != "lasts" or contract["k"] >= number + 2:
                books[contract["ticker"]] = self.sources.book(contract["ticker"])
        left = self.allowance(fight["fight_id"])
        blocked = None if sight is None or sight["allows"] else sight["why"]
        clock = self.sources.clock(fight["fight_id"])
        blocked = feed_behind(number, clock) or blocked
        orders = decide(
            row,
            number,
            offered,
            books,
            gap=self.gap,
            floor=self.floor,
            cap=self.cap,
            budget=left,
            blocked=blocked,
        )
        self._spend(fight["fight_id"], orders)
        stamped = [{**order, "acted_ts": now, "bell_ts": bell} for order in orders]
        self._write(ORDERS, stamped)
        statistics = rounds.to_dicts()  # every round as read: UFC revises them afterwards
        model = {name: row[name] for name in row if name not in ("fight_id", "after_round")}
        self._write(
            CHECKPOINTS,
            [{**base, "status": "traded", "model": model, "statistics": statistics,
              "contracts": len(orders), "bought": sum(o["contracts"] > 0 for o in orders),
              **({"vision": sight} if sight is not None else {}),
              **({"clock": clock} if clock is not None else {})}],
        )  # fmt: skip
        self._report(fight, number, row, orders, now - bell)
        if self.winner_budget is not None:
            self._winner(fight, number, frame, rounds, {"acted_ts": now, "bell_ts": bell}, blocked)
        return "traded"

    def _winner(
        self, fight: Json, number: int, frame: pl.DataFrame, rounds: pl.DataFrame, stamp: Json,
        blocked: str | None,
    ) -> None:  # fmt: skip
        """The winner rule at a round break, on its own pot: sell the yes contracts held of a
        fighter whose best bid is `gap` above the model's chance, then buy a fighter's yes where
        the ask is `gap` below it."""
        fight_id = fight["fight_id"]
        link = self.links.filter(pl.col("fight_id") == fight_id)
        chance = stacked(self.models, frame, rounds) if link.height else None
        if chance is None:
            return
        win = {"win_a": chance, "win_b": 1 - chance}
        tickers = {side: link[f"ticker_{side}"][0] for side in "ab"}
        books = {ticker: self.sources.book(ticker) for ticker in tickers.values()}

        def contract(fighter: str, side: str) -> Json:
            return {"fight_id": fight_id, "rule": "winner", "ticker": tickers[fighter],
                    "side": side, "fighter": fighter, "k": None}  # fmt: skip

        orders = []
        for fighter, ticker in tickers.items():
            held = self.held_e2.get(ticker, 0)
            if held > 0:  # a no costs under a dollar, so `held` dollars never stops it first
                orders += decide(
                    win, number, [contract(fighter, "no")], books, gap=self.gap, floor=self.floor,
                    cap=held / COUNT_SCALE, blocked=blocked, most_e2=held,
                )  # fmt: skip
        orders += decide(
            win, number, [contract(fighter, "yes") for fighter in tickers], books, gap=self.gap,
            floor=self.floor, cap=self.cap, budget=self.winner_allowance(fight_id), blocked=blocked,
        )  # fmt: skip
        for order in orders:
            self._hold(order)
        self._write(ORDERS, [{**order, **stamp} for order in orders])
        done = [
            f"{'SELL' if o['side'] == 'no' else 'BUY'} {o['fighter']} {o['contracts']:.0f}"
            for o in orders
            if o["contracts"] > 0
        ]
        self.log(
            f"    winner: red wins {chance:.2f} (stacked); {', '.join(done) or '-'}; its pot "
            f"spent ${self.winner_spent:,.2f} of ${self.winner_budget:,.0f}"
        )

    def _report(
        self, fight: Json, number: int, row: Json, orders: list[Json], after: timedelta
    ) -> None:
        self.log(
            f"{fight['fighter_a']} vs {fight['fighter_b']} after R{number} "
            f"(+{after.total_seconds():.0f} s): red wins {row['p_sim']:.2f}, distance "
            f"{row['p_distance']:.2f}"
        )
        for order in orders:
            what = order["rule"] + (f" {order['fighter']}" if order["fighter"] else "")
            what += f" k={order['k']}" if order["k"] else ""
            ask = "no ask" if order["best_ask"] is None else f"ask {order['best_ask']:.2f}"
            bought = (
                f"BUY {order['contracts']:.0f} for ${order['paid']:.0f}"
                if order["contracts"] > 0
                else f"held: {order['blocked']}"
                if order.get("blocked")
                else "-"
            )
            self.log(f"    {what:16} model {order['model']:.2f}  {ask:9}  {bought}")
        if self.budget is not None:
            prelims, allowed = self._prelims_spent(), self.budget - self.reserve_main
            held = (
                f" (prelims ${prelims:,.2f} of ${allowed:,.0f};"
                f" ${self.reserve_main:,.0f} kept for the main card)"
                if self.reserve_main
                else ""
            )
            self.log(f"    paper spent ${self.spent:,.2f} of ${self.budget:,.0f}{held}")
