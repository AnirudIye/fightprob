"""Command-line entry point: `fightprob <group> <command>`."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from fightprob.data.build import build_tables
from fightprob.data.sources import fetch_raw
from fightprob.data.ufc_live import DEFAULT_LAST_EVENT, LiveFeed, crawl
from fightprob.markets.kalshi import KalshiPublic
from fightprob.markets.tape import backfill_series, load_markets, load_trades, reconcile_volume
from fightprob.markets.units import COUNT_SCALE

DEFAULT_KALSHI_DIR = Path("data/kalshi")
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PROCESSED_DIR = Path("data/processed")


def _data_fetch(args: argparse.Namespace) -> int:
    fetch_raw(args.raw)
    return 0


def _data_crawl_live(args: argparse.Namespace) -> int:
    feed = LiveFeed()
    try:
        summary = crawl(
            feed, args.raw / "ufc_live", first_event=args.first_event, last_event=args.last_event
        )
    finally:
        feed.close()
    print(
        f"{summary.events_saved} events saved, {summary.events_cached} already on disk, "
        f"{summary.events_missing} ids without a finished event, "
        f"{summary.fights_saved} fights saved, {feed.requests_made} requests"
    )
    return 0


def _data_build(args: argparse.Namespace) -> int:
    for name, value in build_tables(args.raw, args.out, args.kalshi).items():
        print(f"{name:32} {value}")
    return 0


def _kalshi_backfill(args: argparse.Namespace) -> int:
    client = KalshiPublic()
    try:
        summary = backfill_series(
            client, args.series, args.out, limit=args.limit, refresh=args.refresh
        )
    finally:
        client.close()
    print(
        f"{args.series}: {summary.events_seen} events seen, {summary.events_written} written, "
        f"{summary.events_skipped} already on disk, {summary.trades_written} trades, "
        f"{client.requests_made} requests"
    )
    return 0


def _kalshi_verify(args: argparse.Namespace) -> int:
    """Check that volume summed from the tape matches the exchange's published volume.

    A few archived markets are missing a handful of trades, so a market fails only when
    the tape exceeds the published figure or falls short by more than the tolerance.
    """
    markets = load_markets(args.out, args.series)
    report = reconcile_volume(markets, load_trades(args.out, args.series)).with_columns(
        relative=pl.col("diff_e2") / pl.col("volume_e2").clip(lower_bound=1)
    )
    inexact = report.filter(pl.col("diff_e2") != 0)
    failed = report.filter((pl.col("diff_e2") > 0) | (pl.col("relative") < -args.tolerance))
    totals = report.select(
        published=pl.col("volume_e2").sum().cast(pl.Float64),
        tape=pl.col("tape_volume_e2").sum().cast(pl.Float64),
        trades=pl.col("trade_count").sum().cast(pl.Int64),
        worst=pl.col("relative").min().fill_null(0.0),
    ).row(0, named=True)
    overall = (totals["tape"] - totals["published"]) / max(totals["published"], 1.0)
    print(
        f"{args.series}: {report.height} markets, {totals['trades']:,} trades, "
        f"{totals['published'] / COUNT_SCALE:,.0f} contracts published"
    )
    print(
        f"exact match: {report.height - inexact.height} markets; tape short: {inexact.height} "
        f"(worst {totals['worst']:.4%}); overall gap {overall:.5%}; "
        f"outside tolerance: {failed.height}"
    )
    if failed.height:
        with pl.Config(tbl_rows=20, tbl_width_chars=120):
            print(failed.sort("relative").head(20))
    return 1 if failed.height else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fightprob")
    groups = parser.add_subparsers(dest="group", required=True)

    kalshi = groups.add_parser("kalshi", help="Kalshi public market data")
    commands = kalshi.add_subparsers(dest="command", required=True)

    backfill = commands.add_parser("backfill", help="download a series' trade tape to Parquet")
    backfill.add_argument("--series", default="KXUFCFIGHT")
    backfill.add_argument("--out", type=Path, default=DEFAULT_KALSHI_DIR)
    backfill.add_argument("--limit", type=int, help="only the N most recent events")
    backfill.add_argument("--refresh", action="store_true", help="re-download events on disk")
    backfill.set_defaults(func=_kalshi_backfill)

    verify = commands.add_parser("verify", help="reconcile tape volume with published volume")
    verify.add_argument("--series", default="KXUFCFIGHT")
    verify.add_argument("--out", type=Path, default=DEFAULT_KALSHI_DIR)
    verify.add_argument("--tolerance", type=float, default=0.005, help="allowed shortfall")
    verify.set_defaults(func=_kalshi_verify)

    data = groups.add_parser("data", help="fight statistics, scorecards and odds")
    data_commands = data.add_subparsers(dest="command", required=True)

    fetch = data_commands.add_parser("fetch", help="download the pinned raw files")
    fetch.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    fetch.set_defaults(func=_data_fetch)

    live = data_commands.add_parser("crawl-live", help="save UFC's live-stats feed (scorecards)")
    live.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    live.add_argument("--first-event", type=int, default=1)
    live.add_argument("--last-event", type=int, default=DEFAULT_LAST_EVENT)
    live.set_defaults(func=_data_crawl_live)

    build = data_commands.add_parser("build", help="build the processed tables")
    build.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    build.add_argument("--out", type=Path, default=DEFAULT_PROCESSED_DIR)
    build.add_argument("--kalshi", type=Path, default=DEFAULT_KALSHI_DIR)
    build.set_defaults(func=_data_build)

    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
