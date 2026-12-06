"""`fightprob paper ...`: paper trading on the model during a card, a rehearsal on a past
card, and settling a run. Simulated orders only: nothing here can place a real one."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from fightprob.edge.venues import kalshi_open_fights
from fightprob.eval import distance as dist
from fightprob.eval import method as mv
from fightprob.eval import rounds as rnd
from fightprob.feed.watch import candidate_ids, card_starts, feed_client, fetch, find_event
from fightprob.markets.kalshi import KalshiPublic
from fightprob.markets.tape import load_markets, load_trades, markets_frame, trades_frame
from fightprob.models.inround import FIT_FROM, InRound, fitted, moments
from fightprob.models.logistic import EvidenceModel
from fightprob.models.winner import WinnerModels, fit_models
from fightprob.paper import replay
from fightprob.paper.live import (
    CAP,
    CHECKPOINTS,
    FLOOR,
    GAP,
    KNOCKDOWNS,
    ORDERS,
    Recording,
    Sources,
    Trader,
    card,
    chances,
    contracts,
    fight_frame,
    ladders,
    round_rows,
)
from fightprob.paper.settle import load_run, settle, summary, timing
from fightprob.paper.vision import stored, watched

Json = dict[str, Any]

DEFAULT_RECORDINGS = Path("data/feed_watch")
DEFAULT_OUT = Path("data/paper")
DEFAULT_PROCESSED = Path("data/processed")
DEFAULT_KALSHI = Path("data/kalshi")
DEFAULT_RAW = Path("data/raw")
DEFAULT_DERIVED = Path("data/video/derived")
DEFAULT_MANIFEST = Path("corpus/manifest.csv")
WINNER_SERIES = "KXUFCFIGHT"
PROP_SERIES = (mv.SERIES, dist.SERIES, rnd.SERIES)
RUN_FILES = (CHECKPOINTS, ORDERS, KNOCKDOWNS, "settled.csv")

# The live run's sizes: $1,000 for the whole card, at most $50 a buy, so that about twenty
# buys (the past cards averaged nineteen) fit in it.
LIVE_BUDGET = 1000.0
LIVE_CAP = 50.0
# Of it, this much is kept for the main card: the prelims share the rest.
LIVE_RESERVE_MAIN = 400.0
# The winner rule's pot a card, apart from the budget ("allocate an extra 1000 seperately").
WINNER_BUDGET = 1000.0

# The models a run can trade on, each a set of finish-risk settings laid over the current
# model's. `paper live` runs them side by side, each with its own budget and folder, on the same
# reads of the feed and the books. Only the current model is left: the shorter finish-risk
# model (100 boosting rounds) that ran beside it in October 2026 is now its own setting.
MODELS: dict[str, dict[str, Any]] = {"current": {}}
# Traders acting at the same moment share a read made this recently.
SHARE_S = 1.5

PAPER_ONLY = (
    "Paper trading: every order is a line in a file. Kalshi is read through its public, "
    "account-free API, which cannot place orders."
)


def fit_cutoff(event_date: date) -> date:
    """The model is fitted on fights before the day before the card: the card's date here is
    its first segment's date in UTC, a day after its local date when it starts after midnight
    UTC, and its own fights must not be in the fit."""
    return event_date - timedelta(days=1)


def run_folder(base: Path, model: str) -> Path:
    """Where a run with `model` writes: the base folder for the current model, a sibling with
    the model's name after it for another."""
    return base if model == "current" else base.with_name(f"{base.name}-{model}")


def shared[T](read: Callable[..., T], seconds: float = SHARE_S) -> Callable[..., T]:
    """`read`, with each answer kept for `seconds`, so traders acting at the same moment see
    the same page and the same books."""
    kept: dict[tuple[Any, ...], tuple[float, T]] = {}

    def again(*args: Any) -> T:
        key = tuple(tuple(arg) if isinstance(arg, list) else arg for arg in args)
        now = time.monotonic()
        hit = kept.get(key)
        if hit is not None and now - hit[0] < seconds:
            return hit[1]
        value = read(*args)
        kept[key] = (now, value)
        return value

    return again


def tagged(tag: str) -> Callable[[str], None]:
    return lambda message: print(f"{tag}{message}")


def frozen_models(
    processed: Path, before: date, cache: Path, hazard_params: dict[str, Any] | None = None
) -> WinnerModels:
    """The model fitted on every fight before `before`, kept in `cache` so a restart uses
    the same one; `hazard_params` changes the finish-risk model's settings alone. A kept model
    from before the evidence model replaced the logistic regression is refused, by name."""
    if cache.exists():
        stale = SystemExit(
            f"{cache} was fitted by an older version of the model: "
            "move it away and run again to refit"
        )
        try:
            with cache.open("rb") as handle:
                models: WinnerModels = pickle.load(handle)  # written by this function only
        except (AttributeError, ImportError, pickle.UnpicklingError) as error:
            raise stale from error
        if not isinstance(models.logistic, EvidenceModel):
            raise stale
        return models
    fights = pl.read_parquet(processed / "fights.parquet")
    rounds = pl.read_parquet(processed / "rounds.parquet")
    judges = pl.read_parquet(processed / "judge_rounds.parquet")
    models = fit_models(fights, rounds, judges, before, hazard_params=hazard_params)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as handle:
        pickle.dump(models, handle)
    return models


def frozen_inround(processed: Path, before: date, cache: Path) -> InRound:
    """The in-round model fitted on the moments before `before` as `eval inround` fits it, kept in
    `cache` so a restart uses the same one."""
    if cache.exists():
        with cache.open("rb") as handle:
            kept: InRound = pickle.load(handle)  # written by this function only
        return kept
    tables = {name: pl.read_parquet(processed / f"{name}.parquet") for name in
              ("fights", "rounds", "judge_rounds", "actions", "round_times")}  # fmt: skip
    grid = moments(tables["fights"], tables["actions"], tables["round_times"])
    model, _ = fitted(
        tables["fights"], tables["rounds"], tables["judge_rounds"], grid, FIT_FROM, before
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as handle:
        pickle.dump(model, handle)
    return model


def _show_contracts(fights: pl.DataFrame, links: pl.DataFrame, offered: pl.DataFrame) -> None:
    counts = (
        offered.group_by("fight_id", "rule").len().pivot(on="rule", index="fight_id", values="len")
    )
    table = (
        fights.select("fight_id", "fighter_a", "fighter_b", "scheduled_rounds")
        .join(links.select("fight_id", "event_ticker"), on="fight_id", how="left")
        .join(counts, on="fight_id", how="left")
    )
    with pl.Config(tbl_rows=30, tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=40):
        print(table.drop("fight_id"))
    missing = table.filter(pl.col("event_ticker").is_null())
    if missing.height:
        print(f"{missing.height} fights have no Kalshi winner market and will not be traded")


def _open_markets(kalshi: KalshiPublic, series: str) -> pl.DataFrame:
    rows = [
        {"ticker": m["ticker"], "event_ticker": event["event_ticker"]}
        for event in kalshi.open_events(series)
        for m in event.get("markets") or []
        if m.get("status") == "active"
    ]
    return pl.DataFrame(rows, schema={"ticker": pl.String, "event_ticker": pl.String})


def live_page(client: httpx.Client, live_fight_id: int) -> Json | None:
    """A fight's page in UFC's live feed (its round statistics), or None if it can't be read."""
    try:
        response = client.get(f"/fight/live/{live_fight_id}.json")
    except httpx.TransportError:
        return None
    if response.status_code != 200:
        return None
    try:
        detail = response.json().get("LiveFightDetail")
    except ValueError:
        return None
    return detail if isinstance(detail, dict) else None


def _newest_recording(root: Path) -> Path | None:
    folders = sorted(root.glob("*/event-*"), key=lambda path: path.stat().st_mtime)
    return folders[-1] if folders else None


def _kalshi_contracts(
    kalshi: KalshiPublic, fights: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    winners = pl.DataFrame(
        [vars(f) | {"close_ts": None} for f in kalshi_open_fights(kalshi)],
        schema={"event_ticker": pl.String, "event_date": pl.Date, "fighter_a": pl.String,
                "fighter_b": pl.String, "ticker_a": pl.String, "ticker_b": pl.String,
                "close_ts": pl.Datetime("us", "UTC")},
    )  # fmt: skip
    markets = {series: _open_markets(kalshi, series) for series in PROP_SERIES}
    return contracts(fights, winners, markets)


def _check(args: argparse.Namespace) -> int:
    """Before the card: find it in the feed, match its fights to Kalshi, read a book of each
    kind, and fit the model the live run will use."""
    print(PAPER_ONLY)
    client = feed_client()
    try:
        if args.event is not None:
            poll = fetch(client, args.event)
            found = (args.event, poll.event) if poll.event else None
        else:
            candidates = candidate_ids(args.raw / "ufc_live" / "events")
            print(
                f"looking for the next card among {len(candidates)} event ids (one read every 2 s)"
            )
            found = find_event(client, candidates)
    finally:
        client.close()
    if found is None:
        print("no card found in the feed: pass --event")
        return 1
    event_id, event = found
    fights = card(event)
    due = min(card_starts(event))
    local = f"{due.astimezone():%a %d %b %H:%M}"
    print(
        f"event {event_id}: {event.get('Name')}, first segment due {local} local time "
        f"({due:%H:%M} UTC), {fights.height} fights"
    )
    kalshi = KalshiPublic()
    try:
        links, offered = _kalshi_contracts(kalshi, fights)
        _show_contracts(fights, links, offered)
        for rule in ("decision", "distance", "lasts"):
            some = offered.filter(pl.col("rule") == rule)
            if some.height == 0:
                print(f"no {rule} contracts found")
                continue
            ticker, side = some["ticker"][0], some["side"][0]
            ladder = ladders(kalshi.orderbook(ticker))[side]
            best = f"no {side} asks"
            if ladder:
                top = ladder[0]
                best = f"best {side} ask {top.price_e4 / 1e4:.2f} for {top.size_e2 / 100:,.0f}"
            print(f"book {ticker}: {best}, {len(ladder)} price levels")
    finally:
        kalshi.close()
    event_date = fights["event_date"][0]
    base = args.out / f"{event_date}-event-{event_id}"
    cutoff = fit_cutoff(event_date)
    for name, params in MODELS.items():
        started = time.monotonic()
        cache = run_folder(base, name) / "models.pkl"
        frozen_models(args.processed, cutoff, cache, params)
        seconds = time.monotonic() - started
        print(f"{name} model fitted on fights before {cutoff} in {seconds:.0f} s, kept in {cache}")
    print(f"ready. On the night: uv run fightprob feed watch --event {event_id}")
    return 0


def _live(args: argparse.Namespace) -> int:
    print(PAPER_ONLY)
    folder = args.recording
    waited = 0
    while folder is None or not (folder / "event.json").exists():
        folder = args.recording or _newest_recording(args.root)
        if folder is not None and (folder / "event.json").exists():
            break
        if waited == 0:
            print(f"waiting for `fightprob feed watch` to start a recording under {args.root} ...")
        time.sleep(5)
        waited += 5
    event = json.loads((folder / "event.json").read_text(encoding="utf-8"))
    fights = card(event)
    print(f"recording {folder}: {event.get('Name')}, {fights.height} fights")

    kalshi = KalshiPublic()
    links, offered = _kalshi_contracts(kalshi, fights)
    _show_contracts(fights, links, offered)

    event_date = fights["event_date"][0]
    base = args.out / f"{event_date}-event-{event.get('EventId')}"
    before = args.before or fit_cutoff(event_date)
    client = feed_client()

    def page(live_fight_id: int) -> Json | None:
        return live_page(client, live_fight_id)

    def book(ticker: str) -> Json:
        try:
            return kalshi.orderbook(ticker)
        except httpx.HTTPError:
            return {}

    def trades(tickers: list[str], start: datetime, end: datetime) -> pl.DataFrame:
        raw = [
            t for ticker in tickers
            for t in kalshi.trades(ticker, int(start.timestamp()), int(end.timestamp()) + 1)
        ]  # fmt: skip
        found = trades_frame(raw)
        return found.filter((pl.col("created_ts") > start) & (pl.col("created_ts") <= end))

    # An independent live clock per fight (Kalshi's live data), to skip buying when UFC's feed
    # is a round or more behind the fight.
    try:
        found = kalshi.fight_milestones(f"{event_date - timedelta(days=1)}T00:00:00Z")
    except httpx.HTTPError:
        found = {}
    milestones = {
        row["fight_id"]: found[row["event_ticker"]]
        for row in links.iter_rows(named=True)
        if row["event_ticker"] in found
    }
    print(f"live clock (Kalshi's live data) for {len(milestones)} of {links.height} fights")

    def clock(fight_id: str) -> Json | None:
        if fight_id not in milestones:
            return None
        try:
            return kalshi.fight_clock(milestones[fight_id])
        except httpx.HTTPError:
            return None

    sources = Sources(shared(page), shared(book), shared(trades), shared(clock))
    traders = []

    def make_trader(name: str, out: Path, model: str, vision: Any = None, **noted: Any) -> Trader:
        models = frozen_models(args.processed, before, out / "models.pkl", MODELS[model])
        meta = {"event": event.get("Name"), "event_id": event.get("EventId"),
                "recording": str(folder), "model": model, "hazard_params": MODELS[model],
                "gap": args.gap, "floor": args.floor, "cap": args.cap, "budget": args.budget,
                "reserve_main": args.reserve_main, "fit_before": str(before),
                "started": datetime.now(UTC).isoformat(), **noted,
                **({"winner_budget": args.winner_budget} if args.winner else {})}  # fmt: skip
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        links.write_csv(out / "links.csv")
        offered.write_csv(out / "contracts.csv")
        many = len(args.models) > 1 or args.vision_looks is not None
        print(f"{name} (fitted on fights before {before}): paper buys into {out}")
        return Trader(
            Recording(folder), fights, links, offered, models, sources, out,
            gap=args.gap, floor=args.floor, cap=args.cap, budget=args.budget,
            reserve_main=args.reserve_main,
            vision=vision, log=tagged(f"[{name}] " if many else ""),
            settle_offsets=(10, 20, 45, 60, 90),
            winner_budget=args.winner_budget if args.winner else None,
        )  # fmt: skip

    for name in args.models:
        traders.append(make_trader(name, run_folder(base, name), name))
    if args.vision_looks is not None:
        # The current model, buying only where the video agrees with the feed (paper.vision).
        out = base.with_name(f"{base.name}-vision")
        out.mkdir(parents=True, exist_ok=True)
        seen = watched(args.vision_looks, folder / "changes.jsonl", args.marks)
        traders.append(
            make_trader("vision", out, "current", seen, vision_looks=str(args.vision_looks),
                   marks=str(args.marks) if args.marks else None)
        )  # fmt: skip
    print(
        f"budget ${args.budget:,.0f} a model, ${args.reserve_main:,.0f} of it kept for the main "
        f"card, at most ${args.cap:,.0f} a contract a round break. Ctrl-C stops it, and running "
        "it again carries on"
    )
    if args.winner:
        print(
            f"winner rule: its own ${args.winner_budget:,.0f} a model for the fight-winner "
            f"markets, at most ${args.cap:,.0f} a buy; sells are not charged to it"
        )
    try:
        while not all([trader.step(datetime.now(UTC)) for trader in traders]):
            time.sleep(1.0)
        print("the card is final")
    except KeyboardInterrupt:
        print("stopped by hand")
    finally:
        client.close()
        kalshi.close()
    for trader in traders:
        print(f"after the card: uv run fightprob paper settle --folder {trader.out}")
    return 0


def _rehearse(args: argparse.Namespace) -> int:
    event = replay.load_gz(args.raw / "ufc_live" / "events" / f"{args.event}.json.gz")
    delay = timedelta(seconds=args.delay)
    out = run_folder(args.out / f"rehearsal-event-{args.event}", args.model)
    if args.vision or args.vision_looks:
        out = out.with_name(f"{out.name}-vision")
    if args.knockdowns:
        out = out.with_name(f"{out.name}-knockdown")
    if args.winner:
        out = out.with_name(f"{out.name}-winner")
    for name in RUN_FILES:  # a rehearsal starts afresh; the model is kept
        (out / name).unlink(missing_ok=True)
    first, last = replay.write_recording(event, out / "recording", delay)
    fights = card(event)
    event_date = fights["event_date"][0]
    print(
        f"{event.get('Name')} ({event_date}): {fights.height} fights; entries appear "
        f"{args.delay:g} s after their timestamps; books are the purchases of the next 30 s"
    )

    near = (pl.col("event_date") - event_date).dt.total_days().abs() <= 2
    winners = replay.winner_listings(load_markets(args.kalshi, WINNER_SERIES)).filter(near)
    markets = {
        s: load_markets(args.kalshi, s).select("ticker", "event_ticker") for s in PROP_SERIES
    }
    links, offered = contracts(fights, winners, markets)
    _show_contracts(fights, links, offered)
    models = frozen_models(
        args.processed, fit_cutoff(event_date), out / "models.pkl", MODELS[args.model]
    )

    winner_tickers = [*links["ticker_a"], *links["ticker_b"]]
    winner_trades = load_trades(args.kalshi, WINNER_SERIES).filter(
        pl.col("ticker").is_in(winner_tickers)
    )
    prop_trades = pl.concat(
        [
            load_trades(args.kalshi, s).filter(pl.col("ticker").is_in(offered["ticker"]))
            for s in PROP_SERIES
        ]
    )
    clock = replay.Clock(first - timedelta(minutes=1))
    sources = Sources(
        replay.fight_pages(event, args.raw / "ufc_live" / "fights", clock),
        # The knockdown and winner rules trade winner contracts: their tape stands in for books.
        replay.tape_books(
            pl.concat([prop_trades, winner_trades])
            if args.knockdowns or args.winner
            else prop_trades,
            clock,
        ),
        replay.tape_trades(winner_trades),
    )
    vision = (
        watched(args.vision_looks, out / "recording" / "changes.jsonl", args.marks)
        if args.vision_looks
        else stored(args.derived, args.manifest, args.processed / "live_fights.parquet")
        if args.vision
        else None
    )
    inround = (
        frozen_inround(args.processed, fit_cutoff(event_date), out / "inround.pkl")
        if args.knockdowns
        else None
    )
    trader = Trader(
        Recording(out / "recording"), fights, links, offered, models, sources, out,
        gap=args.gap, floor=args.floor, cap=args.cap, budget=args.budget,
        reserve_main=args.reserve_main,
        vision=vision, log=print if args.verbose else lambda _: None, inround=inround,
        winner_budget=args.winner_budget if args.winner else None,
    )  # fmt: skip
    while clock.now <= last + timedelta(minutes=10) and not trader.step(clock.now):
        clock.now += timedelta(seconds=1)

    _, checkpoints = load_run(out)
    print(timing(checkpoints).group_by("status").len().sort("status"))
    _report(out, _local_results(args.kalshi))
    _same_model(models, fights, args)
    return 0


def _same_model(models: WinnerModels, fights: pl.DataFrame, args: argparse.Namespace) -> None:
    """The model on the feed's statistics against the model on the official ones."""
    live = pl.read_parquet(args.processed / "live_fights.parquet").drop_nulls("fight_id")
    official = pl.read_parquet(args.processed / "rounds.parquet")
    known = pl.read_parquet(args.processed / "fights.parquet")
    biggest, compared = 0.0, 0
    for fight in fights.iter_rows(named=True):
        match = live.filter(pl.col("live_fight_id") == fight["live_fight_id"])
        page_path = args.raw / "ufc_live" / "fights" / f"{fight['live_fight_id']}.json.gz"
        if match.height == 0 or not page_path.exists():
            continue
        fight_id = match["fight_id"][0]
        row = known.filter(pl.col("fight_id") == fight_id)
        if row.height == 0 or not match["a_is_red"][0]:
            continue
        prior = row["prior"][0]
        if prior is None:
            continue  # the model needs a pre-fight price
        frame = fight_frame(
            fight_id, fight["event_date"], fight["scheduled_rounds"], prior, fight["weight_class"]
        )
        feed = round_rows(replay.load_gz(page_path), fight_id, fight["a_id"])
        mine = chances(models, frame, feed)
        theirs = chances(models, frame, official.filter(pl.col("fight_id") == fight_id))
        both = mine.join(theirs, on="after_round", suffix="_official")
        for name in ("p_sim", "p_distance", "decision_a", "decision_b"):
            gap = both.select((pl.col(name) - pl.col(f"{name}_official")).abs().max()).item()
            biggest = max(biggest, gap or 0.0)
        compared += both.height
    print(f"model on the feed's statistics against the official ones: {compared} round breaks, "
          f"largest difference {biggest:.2e}")  # fmt: skip


def _local_results(kalshi_dir: Path) -> pl.DataFrame:
    parts = [
        load_markets(kalshi_dir, s).select("ticker", "result")
        for s in (WINNER_SERIES, *PROP_SERIES)
    ]
    return pl.concat(parts).filter(pl.col("result").is_in(["yes", "no"]))


def _report(folder: Path, results: pl.DataFrame) -> pl.DataFrame:
    orders, checkpoints = load_run(folder)
    settled = settle(orders, results)
    settled.write_csv(folder / "settled.csv")
    with pl.Config(tbl_rows=40, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        print("\nround breaks:")
        print(timing(checkpoints))
        print("\nbuys:")
        print(
            settled.filter(pl.col("contracts") > 0).select(
                "fight_id",
                "after_round",
                "rule",
                "fighter",
                "k",
                "model",
                "best_ask",
                "contracts",
                "paid",
                "fee",
                "result",
                "pnl",
            )  # fmt: skip
        )
        print("\nby rule:")
        print(summary(settled))
    sold = (pl.col("rule") == "winner") & (pl.col("side") == "no") & (pl.col("contracts") > 0)
    sells = settled.filter(sold).height
    if sells:
        print(
            f"winner: {sells} sells, listed among the buys as a no on the fighter's contract "
            "(Kalshi nets it against the yes held); not counted as buys or as money paid"
        )
    print(f"written: {folder / 'settled.csv'}")
    return settled


def _settle(args: argparse.Namespace) -> int:
    folder = args.folder
    if folder is None:
        runs = sorted(args.out.glob("*-event-*"), key=lambda path: path.stat().st_mtime)
        folder = runs[-1] if runs else None
    if folder is None or not (folder / ORDERS).exists():
        print(f"no paper run under {args.out}: pass --folder")
        return 1
    orders, _ = load_run(folder)
    results = (
        _local_results(args.kalshi)
        if args.kalshi.exists()
        else pl.DataFrame(schema={"ticker": pl.String, "result": pl.String})
    )
    wanted = orders.filter(pl.col("contracts") > 0).join(results, on="ticker", how="anti")
    if wanted.height:
        kalshi = KalshiPublic()
        try:
            events = wanted["ticker"].str.replace(r"-[^-]+$", "").unique().to_list()
            fetched = markets_frame(m for e in events for m in kalshi.markets(e))
        finally:
            kalshi.close()
        results = pl.concat(
            [
                results,
                fetched.select("ticker", "result").filter(pl.col("result").is_in(["yes", "no"])),
            ]
        ).unique("ticker")
    print(folder)
    _report(folder, results)
    return 0


def _winner_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--winner",
        action="store_true",
        help="also trade the fight-winner markets at each round break, from a pot of its own: "
        "buy a fighter where the model is the gap above the ask, sell what is held where the "
        "bid is the gap above the model",
    )
    command.add_argument(
        "--winner-budget",
        type=float,
        default=WINNER_BUDGET,
        help="dollars for the winner rule on the card, fees included, apart from --budget; it "
        "holds back the same share for the main card as --budget does",
    )


def add_commands(groups: Any) -> None:
    paper = groups.add_parser("paper", help="paper trading on the model during a card (simulated)")
    commands = paper.add_subparsers(dest="command", required=True)

    live = commands.add_parser(
        "live",
        help="during a card: act on each round break from the recorder's log (simulated orders)",
        description=(
            f"{PAPER_ONLY} Start `fightprob feed watch` first: this reads its recording, reads "
            "each fight's live page from UFC's feed once a round has ended (the owner's "
            "decision, as for the recorder), and Kalshi's order books."
        ),
    )
    live.add_argument("--recording", type=Path, help="the recorder's folder (default: the newest)")
    live.add_argument("--root", type=Path, default=DEFAULT_RECORDINGS)
    live.add_argument("--out", type=Path, default=DEFAULT_OUT)
    live.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    live.add_argument("--before", type=date.fromisoformat, help="fit on fights before this")
    live.add_argument(
        "--gap", type=float, default=GAP, help="how far the model must be above the ask"
    )
    live.add_argument(
        "--cap", type=float, default=LIVE_CAP, help="dollars per contract per round break"
    )
    live.add_argument(
        "--floor",
        type=float,
        default=FLOOR,
        help="no buy where the best ask is under this (0 turns it off)",
    )
    live.add_argument(
        "--budget",
        type=float,
        default=LIVE_BUDGET,
        help="dollars for the whole card, fees included",
    )
    live.add_argument(
        "--reserve-main",
        type=float,
        default=LIVE_RESERVE_MAIN,
        help="dollars of the budget kept for the main card",
    )
    live.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=list(MODELS),
        help="the models to trade on, side by side, each with its own budget",
    )  # fmt: skip
    live.add_argument(
        "--vision-looks",
        type=Path,
        help="the log of `fightprob video watch`: adds a trader on the current model that buys "
        "only where the video agrees with the feed",
    )
    live.add_argument(
        "--marks", type=Path, help="the owner's stream marks (`feed mark`), for the stream delay"
    )
    _winner_arguments(live)
    live.set_defaults(func=_live)

    rehearse = commands.add_parser(
        "rehearse", help="run the paper trader on a past card from saved data"
    )
    rehearse.add_argument(
        "--event", type=int, required=True, help="the feed's event id (1344: 10 Oct)"
    )
    rehearse.add_argument("--delay", type=float, default=10.0, help="seconds the feed posts late")
    rehearse.add_argument("--out", type=Path, default=DEFAULT_OUT)
    rehearse.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    rehearse.add_argument("--kalshi", type=Path, default=DEFAULT_KALSHI)
    rehearse.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    rehearse.add_argument("--gap", type=float, default=GAP)
    rehearse.add_argument("--cap", type=float, default=CAP)
    rehearse.add_argument(
        "--floor",
        type=float,
        default=FLOOR,
        help="no buy where the best ask is under this (0 turns it off)",
    )
    rehearse.add_argument("--budget", type=float, help="dollars for the whole card (default: none)")
    rehearse.add_argument(
        "--reserve-main", type=float, default=0.0, help="dollars kept for the main card"
    )
    rehearse.add_argument("--model", choices=list(MODELS), default="current")
    rehearse.add_argument("--verbose", action="store_true", help="print every round break")
    rehearse.add_argument(
        "--vision",
        action="store_true",
        help="buy only where the stored video agrees with the feed about the round",
    )
    rehearse.add_argument(
        "--vision-looks", type=Path, help="a log of looks, read as `paper live` reads it"
    )
    rehearse.add_argument("--marks", type=Path, help="stream marks for --vision-looks")
    rehearse.add_argument(
        "--knockdowns",
        action="store_true",
        help="also buy a fighter's winner contract after each knockdown where the in-round model "
        "is the gap above the ask (`models.inround`)",
    )
    rehearse.add_argument("--derived", type=Path, default=DEFAULT_DERIVED)
    rehearse.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    _winner_arguments(rehearse)
    rehearse.set_defaults(func=_rehearse)

    check = commands.add_parser(
        "check", help="before a card: find it, match its fights to Kalshi, fit the model"
    )
    check.add_argument("--event", type=int, help="the feed's event id (default: find the next)")
    check.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    check.add_argument("--out", type=Path, default=DEFAULT_OUT)
    check.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    check.set_defaults(func=_check)

    settle_cmd = commands.add_parser("settle", help="settle a paper run on Kalshi's results")
    settle_cmd.add_argument("--folder", type=Path, help="a run (default: the newest)")
    settle_cmd.add_argument("--out", type=Path, default=DEFAULT_OUT)
    settle_cmd.add_argument("--kalshi", type=Path, default=DEFAULT_KALSHI)
    settle_cmd.set_defaults(func=_settle)
