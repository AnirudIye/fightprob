"""`fightprob feed ...`: watch UFC's live feed during a card, and how late it posts."""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.feed.delays import FAST_S, MAX_GAP_S, report
from fightprob.feed.mark import HELP, delays, mark
from fightprob.feed.watch import (
    CHANGES,
    IDLE_INTERVAL_S,
    INTERVAL_S,
    MAX_HOURS,
    candidate_ids,
    card_starts,
    feed_client,
    find_event,
    folder_for,
    read_jsonl,
    watch,
)

DEFAULT_ROOT = Path("data/feed_watch")
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_KALSHI_DIR = Path("data/kalshi")
MIN_INTERVAL_S = 1.0

TERMS = (
    "UFC.com's terms of use restrict automated access to its site and data, so whether to "
    "run this during a card is the owner's decision. It only reads: one request every ~2 s "
    "(every minute while the card is more than 15 minutes off), a User-Agent that names it, "
    "and it stops as soon as the feed refuses a request. Through timeouts and server errors "
    "it waits longer between reads, up to 16 s, and carries on."
)


def _watch(args: argparse.Namespace) -> int:
    if args.interval < MIN_INTERVAL_S:
        print(f"--interval below {MIN_INTERVAL_S:g} s is not polite enough")
        return 2
    print(TERMS)
    client = feed_client()
    try:
        event_id = args.event
        if event_id is None:
            candidates = candidate_ids(args.raw / "ufc_live" / "events")
            if not candidates:
                print("no crawled events to search from: pass --event")
                return 2
            print(f"looking for tonight's card among {len(candidates)} event ids")
            found = find_event(client, candidates, interval_s=args.interval)
            if found is None:
                print("no unfinished card starting within the next day and a half: pass --event")
                return 1
            event_id, event = found
            due = min(card_starts(event))
            print(f"event {event_id}: {event.get('Name')}, due {due:%Y-%m-%d %H:%M} UTC")
            time.sleep(args.interval)  # the search's last request counts towards the pace
        folder = folder_for(args.root, event_id, date.today())
        print(f"recording to {folder}; Ctrl-C stops it, and running it again carries on")
        summary = watch(
            client,
            event_id,
            folder,
            interval_s=args.interval,
            idle_interval_s=args.idle_interval,
            max_hours=args.max_hours,
        )
    finally:
        client.close()
    print(
        f"stopped: {summary.stopped}. {summary.polls} reads ({summary.failed} failed), "
        f"{summary.changes} log changes, {summary.knockdowns} knockdowns"
    )
    print("after the card: uv run fightprob kalshi backfill --limit 30")
    print(f"then: uv run fightprob feed report --folder {folder}")
    return 1 if summary.gave_up else 0


def _newest(root: Path) -> Path | None:
    folders = sorted(root.glob("*/event-*"))
    return folders[-1] if folders else None


def _report(args: argparse.Namespace) -> int:
    folder = args.folder or _newest(args.root)
    if folder is None or not folder.is_dir():
        print(f"no recording under {args.root}: run `fightprob feed watch` during a card")
        return 1
    tables: dict[str, Any] = report(folder, args.kalshi)
    event, reads = tables["event"], tables["reads"]
    print(f"{folder}: {event.get('Name', 'unknown event')}")
    gap = reads["median_gap_s"]
    print(
        f"{reads['reads']} reads ({reads['failed']} failed), "
        + (f"median {gap:.1f} s apart, longest gap {reads['max_gap_s']:.0f} s" if gap else "")
    )
    ahead = reads["clock_ahead_s"]
    if ahead is not None:
        print(f"this machine's clock against CloudFront's: {ahead:+.1f} s (to about a second)")
    with pl.Config(tbl_rows=40, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        print(f"\nPosting delay by entry type (reads within {MAX_GAP_S:g} s of the one before; "
              f"within_fast = share known within {FAST_S} s of the clock moment):")  # fmt: skip
        print(tables["summary"])
        print(f"\nKalshi markets linked to {tables['links'].height} of the card's fights")
        print("Knockdowns: delay, and the scorer's Kalshi price around the clock moment and the "
              "first read (backtest_gain: bought at clock+5, marked a minute later):")  # fmt: skip
        hidden = ("key", "poll_gap_s", "clock+15", "clock+30", "clock+120")  # in the Parquet
        print(tables["knockdowns"].drop(hidden, strict=False))
    tables["delays"].write_parquet(folder / "delays.parquet")
    tables["prices"].write_parquet(folder / "knockdown_prices.parquet")
    print(f"\nwritten: {folder / 'delays.parquet'}, {folder / 'knockdown_prices.parquet'}")
    return 0


def _mark(args: argparse.Namespace) -> int:
    out = args.out or args.root / f"marks-{date.today().isoformat()}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"marking into {out} (it adds to what is there)")
    print(HELP)
    with out.open("a", encoding="utf-8") as handle:
        count = mark(input, handle)
    print(f"{count} marks; after the card: uv run fightprob feed delay --marks {out}")
    return 0


def _delay(args: argparse.Namespace) -> int:
    marks_file = args.marks
    if marks_file is None:
        found = sorted(args.root.glob("marks-*.jsonl"))
        marks_file = found[-1] if found else None
    folder = args.folder or _newest(args.root)
    if marks_file is None or not marks_file.exists() or folder is None:
        print(f"need a marks file and a recording under {args.root}")
        return 1
    table = delays(read_jsonl(marks_file), read_jsonl(folder / CHANGES))
    with pl.Config(tbl_rows=60, tbl_cols=-1, tbl_width_chars=200, float_precision=1):
        print(f"{marks_file} against {folder}:")
        print(table.drop("note"))
        print(
            table.drop_nulls("stream_behind_s")
            .group_by("kind")
            .agg(
                marks=pl.len(),
                stream_behind_s=pl.col("stream_behind_s").median(),
                feed_behind_s=pl.col("feed_behind_s").median(),
                stream_vs_feed_s=pl.col("stream_vs_feed_s").median(),
            )
            .sort("kind")
        )
    unmatched = table["stream_behind_s"].is_null().sum()
    if unmatched:
        print(f"{unmatched} marks had no logged moment of their kind within five minutes")
    return 0


def add_commands(groups: Any) -> None:
    feed = groups.add_parser(
        "feed", help="UFC's live feed during a card: when each entry is posted (read-only)"
    )
    commands = feed.add_subparsers(dest="command", required=True)

    watch_cmd = commands.add_parser(
        "watch",
        help="record when each tracking-log entry first appears (the owner decides to run it)",
        description=(
            "During a card, read UFC's live event JSON every ~2 s and record, for every "
            "entry of each fight's tracking log (knockdowns especially), the time it first "
            f"appeared, beside its round, clock time and timestamp. {TERMS} The report "
            "takes Kalshi's prices from its trade tape (`fightprob kalshi backfill` after the "
            "card). To keep the order books too, run `fightprob edge snapshot --polls 5000 "
            "--interval 5` in a second terminal and stop it with Ctrl-C after the card: it "
            "writes each poll to disk as it goes and keeps what it has read."
        ),
    )
    watch_cmd.add_argument("--event", type=int, help="live event id (default: find tonight's)")
    watch_cmd.add_argument("--interval", type=float, default=INTERVAL_S, help="seconds per read")
    watch_cmd.add_argument(
        "--idle-interval",
        type=float,
        default=IDLE_INTERVAL_S,
        help="seconds per read while the card is more than 15 minutes off",
    )
    watch_cmd.add_argument("--max-hours", type=float, default=MAX_HOURS, help="stop after this")
    watch_cmd.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    watch_cmd.add_argument(
        "--raw", type=Path, default=DEFAULT_RAW_DIR, help="crawled feed, to find tonight's id"
    )
    watch_cmd.set_defaults(func=_watch)

    report_cmd = commands.add_parser(
        "report", help="each entry's posting delay, and Kalshi's price around each knockdown"
    )
    report_cmd.add_argument("--folder", type=Path, help="a recording (default: the newest)")
    report_cmd.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    report_cmd.add_argument("--kalshi", type=Path, default=DEFAULT_KALSHI_DIR)
    report_cmd.set_defaults(func=_report)

    mark_cmd = commands.add_parser(
        "mark", help="while watching: press Enter as the stream shows each round end"
    )
    mark_cmd.add_argument("--out", type=Path, help="marks file (default: one per day)")
    mark_cmd.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    mark_cmd.set_defaults(func=_mark)

    delay_cmd = commands.add_parser(
        "delay", help="how far behind the cage the stream ran, from the marks and the feed"
    )
    delay_cmd.add_argument("--marks", type=Path, help="marks file (default: the newest)")
    delay_cmd.add_argument("--folder", type=Path, help="a recording (default: the newest)")
    delay_cmd.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    delay_cmd.set_defaults(func=_delay)
