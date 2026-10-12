"""Command-line entry point: `fightprob <group> <command>`."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from fightprob.corpus.listing import save_listings
from fightprob.corpus.manifest import match_listings, read_listings, select_corpus
from fightprob.data.build import build_tables
from fightprob.data.sources import fetch_raw
from fightprob.data.ufc_live import DEFAULT_LAST_EVENT, LiveFeed, crawl
from fightprob.markets.kalshi import KalshiPublic
from fightprob.markets.tape import backfill_series, load_markets, load_trades, reconcile_volume
from fightprob.markets.units import COUNT_SCALE

DEFAULT_KALSHI_DIR = Path("data/kalshi")
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_LISTINGS = Path("data/corpus/listings.jsonl")
DEFAULT_MANIFEST = Path("corpus/manifest.csv")


def _corpus_urls(args: argparse.Namespace) -> int:
    """Print one watch URL per manifest row, for the user's own download step."""
    manifest = pl.read_csv(args.manifest)
    if args.tier:
        manifest = manifest.filter(pl.col("tier") == args.tier)
    for video_id in manifest["video_id"].head(args.limit or manifest.height):
        print(f"https://www.youtube.com/watch?v={video_id}")
    return 0


def _corpus_list(args: argparse.Namespace) -> int:
    print(f"{save_listings(args.listings)} unique videos listed in {args.listings}")
    return 0


def _corpus_build(args: argparse.Namespace) -> int:
    fights = pl.read_parquet(args.processed / "fights.parquet")
    matched = match_listings(read_listings(args.listings), fights)
    chosen = select_corpus(matched, fights, target=args.target)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    chosen.write_csv(args.manifest)
    hours = chosen["duration_s"].sum() / 3600
    print(f"{matched.height} fights have a full-fight upload; {chosen.height} selected")
    print(f"{hours:.0f} hours of video, manifest written to {args.manifest}")
    with pl.Config(tbl_rows=12):
        print(chosen.group_by("tier", "method_class").len().sort("tier", "method_class"))
    return 0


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

    corpus = groups.add_parser("corpus", help="video manifest (ids only, no footage)")
    corpus_commands = corpus.add_subparsers(dest="command", required=True)

    listing = corpus_commands.add_parser("list", help="list full-fight uploads on YouTube")
    listing.add_argument("--listings", type=Path, default=DEFAULT_LISTINGS)
    listing.set_defaults(func=_corpus_list)

    manifest = corpus_commands.add_parser("build", help="match uploads to fights, pick ~300")
    manifest.add_argument("--listings", type=Path, default=DEFAULT_LISTINGS)
    manifest.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    manifest.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    manifest.add_argument("--target", type=int, default=300)
    manifest.set_defaults(func=_corpus_build)

    urls = corpus_commands.add_parser("urls", help="print the manifest's video URLs")
    urls.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    urls.add_argument("--tier", choices=["train", "backtest"])
    urls.add_argument("--limit", type=int)
    urls.set_defaults(func=_corpus_urls)

    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
