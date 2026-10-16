"""`fightprob edge ...`: cross-venue discrepancy research. Simulation only."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fightprob.edge.domain import SIMULATION_LABEL, ConfigError, ExperimentConfig, SourceType
from fightprob.edge.experiment import (
    Dataset,
    build_dataset,
    load_dataset,
    run_experiment,
    save_dataset,
    synthetic_dataset,
    write_artifacts,
)
from fightprob.edge.ingest import normalise
from fightprob.edge.report import render
from fightprob.edge.synthetic import PRESETS
from fightprob.edge.venues import (
    PROVENANCE,
    MappedFight,
    SnapshotRun,
    fees_for,
    kalshi_open_fights,
    map_fights,
    record_books,
    venue_config,
)
from fightprob.markets.kalshi import KalshiPublic
from fightprob.markets.polymarket import PolymarketPublic

DEFAULT_ROOT = Path("data/edge")
BENCHMARK_REPORT = Path("benchmarks/edge_benchmark.md")


def _config(args: argparse.Namespace, base: dict[str, Any] | None = None) -> ExperimentConfig:
    """Defaults (or the dataset's own), then the --config file, then each --set on top."""
    payload: dict[str, Any] = dict(base or {})
    if args.config:
        payload.update(json.loads(args.config.read_text()))
    for item in args.set or []:
        name, _, raw = item.partition("=")
        try:
            payload[name] = json.loads(raw)
        except json.JSONDecodeError:
            payload[name] = raw
    return ExperimentConfig.from_json(payload)


def _dataset(args: argparse.Namespace) -> Dataset:
    if args.dataset:
        return load_dataset(args.dataset)
    dataset = synthetic_dataset(args.preset, args.seed, duration_seconds=args.duration,
                                event_rate=args.rate)  # fmt: skip
    save_dataset(dataset, args.root / "datasets")
    return dataset


def _presets(args: argparse.Namespace) -> int:
    for name in PRESETS:
        print(name)
    return 0


def _run(args: argparse.Namespace) -> int:
    # A dataset recorded from real venues carries the configuration that suits it.
    suggested = None
    if args.dataset:
        manifest = json.loads((args.dataset / "manifest.json").read_text())
        suggested = manifest["provenance"].get("suggested_config")
    try:
        config = _config(args, suggested)
    except ConfigError as error:
        print(f"{error.code}: {error}")
        return 2
    dataset = _dataset(args)
    run = run_experiment(
        dataset, config, name=args.name or "", with_sensitivity=args.sensitivity,
        with_holdout=args.holdout,
    )  # fmt: skip
    paths = write_artifacts(run, args.root / "runs", render(run))
    metrics = run.metrics
    status = metrics["order_status_counts"]
    money = metrics["currency"] or ""
    print(SIMULATION_LABEL)
    print(
        f"dataset {dataset.dataset_id}: {dataset.source_type.value}, {dataset.row_count:,} quotes, "
        f"{dataset.rejected_count:,} rejected {dataset.rejected_counts or ''}, "
        f"sha256 {dataset.sha256[:12]}"
    )
    print(f"run {run.run_id}: {metrics['pair_evaluations']:,} comparisons")
    print(f"  decisions {metrics['decision_counts']}")
    if metrics["reason_counts"]:
        print(f"  data-quality reasons {metrics['reason_counts']}")
    print(
        f"  candidates: {metrics['candidate_observations']:,} observations in "
        f"{metrics['candidate_episodes']:,} episodes; simulated orders {metrics['orders']:,} "
        f"({status['FILLED']} filled, {status['PARTIAL_FILL']} partial, "
        f"{status['SIMULATOR_NOT_FILLED']} not filled)"
    )
    print(
        f"  net simulated P&L {metrics['net_simulated_pnl']:.4f} {money} (gross "
        f"{metrics['gross_simulated_pnl']:.4f}, fees {metrics['modeled_fees']:.4f}, slippage "
        f"{metrics['modeled_slippage']:.4f}); max drawdown {metrics['max_drawdown']:.4f}; "
        f"largest residual position {metrics['max_residual_position']}"
    )
    detection = metrics.get("detection")
    if detection and detection["truth_intervals"]:
        print(
            f"  against injected truth: precision {detection['precision']}, recall "
            f"{detection['recall']} ({detection['flagged_observations']} flagged, "
            f"{detection['truth_intervals']} interval(s))"
        )
    print(f"  report: {paths['report']}")
    return 0


def _read_raw(path: Path) -> list[dict[str, Any]]:
    """The records a snapshot appended, skipping a last line cut short by a crash."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def save_snapshot(
    folder: Path,
    *,
    started: datetime,
    run: SnapshotRun,
    fights: list[MappedFight],
    left_out: list[dict[str, Any]],
    interval_s: float,
) -> Dataset | None:
    """Build a dataset from the records in `folder/raw.jsonl`, however the run ended, and
    save it beside them. None when nothing was recorded."""
    records = _read_raw(folder / "raw.jsonl")
    if not records:
        return None
    config = dataclasses.replace(venue_config(), venue_fees=fees_for(fights))
    dataset = build_dataset(
        normalise(records, folder.name),
        dataset_id=folder.name,
        name=f"Kalshi and Polymarket books, {run.polls} poll(s) from {started:%Y-%m-%d %H:%M} UTC",
        source_type=SourceType.APPROVED_ADAPTER,
        provenance=PROVENANCE
        | {
            "polled_from": started.isoformat(),
            "polls": run.polls,
            "interval_s": interval_s,
            "mapping": [fight.mapping_row() for fight in fights],
            "left_out": left_out,
            "skipped_fight_polls": run.skipped,
            "dropped": run.dropped,
            "stopped": run.stopped,
            "error": run.error,
            "suggested_config": config.to_json(),
        },
        created_at=started,
    )
    save_dataset(dataset, folder.parent)
    return dataset


def _snapshot(args: argparse.Namespace) -> int:
    """Poll Kalshi and Polymarket order books for fights on both and save them as a dataset."""
    kalshi, polymarket = KalshiPublic(), PolymarketPublic()
    started = datetime.now(UTC)
    folder = args.root / "datasets" / f"venues-{started:%Y%m%dT%H%M%SZ}"
    try:
        on_kalshi = kalshi_open_fights(kalshi)
        on_polymarket = polymarket.fights(closed=False)
        fights, left_out = map_fights(on_kalshi, on_polymarket, allow_fuzzy=args.allow_fuzzy)
        print(
            f"{len(on_kalshi)} open fights on Kalshi, {len(on_polymarket)} on Polymarket, "
            f"{len(fights)} on both ({len(left_out)} left out as uncertain matches)"
        )
        if not fights:
            print("no fight is listed on both venues right now; nothing saved")
            return 1
        folder.mkdir(parents=True, exist_ok=True)
        print(f"appending to {folder / 'raw.jsonl'} as it goes; Ctrl-C stops and keeps it")
        run = record_books(kalshi, polymarket, fights, folder / "raw.jsonl", polls=args.polls,
                           interval_s=args.interval)  # fmt: skip
    except KeyboardInterrupt:
        print("stopped before the first poll; nothing saved")
        return 1
    finally:
        kalshi.close()
        polymarket.close()
    print(
        f"{run.polls} complete polls, ended: {run.stopped} ({run.skipped} fight-polls skipped "
        f"on unreadable books, {len(run.dropped)} fights dropped)"
    )
    dataset = save_snapshot(folder, started=started, run=run, fights=fights, left_out=left_out,
                            interval_s=args.interval)  # fmt: skip
    if dataset is None:
        print("no book could be read; nothing saved")
        raw = folder / "raw.jsonl"
        if raw.exists() and raw.stat().st_size == 0:
            raw.unlink()
            folder.rmdir()
        return 1
    print(
        f"{dataset.row_count:,} quotes saved to {folder} ({dataset.rejected_count} rejected "
        f"{dataset.rejected_counts or ''})"
    )
    print(f"replay it with: fightprob edge run --dataset {folder} --sensitivity")
    if run.error:
        print(f"the run ended on an unexpected error, after saving: {run.error}")
        return 1
    return 0


def _serve(args: argparse.Namespace) -> int:
    """Run the local API and dashboard. Bound to this machine unless told otherwise."""
    import logging

    import uvicorn

    from fightprob.edge.api import create_app

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(f"{SIMULATION_LABEL}\ndashboard: http://{args.host}:{args.port}/  API docs: /docs")
    uvicorn.run(create_app(args.root), host=args.host, port=args.port, log_level="warning")
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    """Time generation, ingestion and replay at each size and write a short report."""
    rows = []
    for size in args.sizes:
        started = time.perf_counter()
        dataset = synthetic_dataset(
            "brief_discrepancy", 1, duration_seconds=size / args.rate, event_rate=args.rate
        )
        built = time.perf_counter()
        run = run_experiment(dataset, ExperimentConfig())
        done = time.perf_counter()
        metrics = run.metrics
        rows.append(
            (dataset.row_count, built - started, done - built, metrics["pair_evaluations"],
             metrics["candidate_observations"])
        )  # fmt: skip
        print(
            f"{dataset.row_count:>9,} quotes: generate and ingest {built - started:.2f} s, "
            f"replay {done - built:.2f} s"
        )
    lines = [
        "# Engine benchmark",
        "",
        "Synthetic `brief_discrepancy` data, default configuration, one process. Timings are",
        "what this machine measured on this run, not a guarantee for any other.",
        "",
        f"- Machine: {platform.machine()}, {os.cpu_count()} logical cores, {platform.platform()}",
        f"- Python: {platform.python_version()} ({platform.python_implementation()})",
        f"- Procedure: `fightprob edge benchmark --sizes {' '.join(map(str, args.sizes))}`;",
        "  wall-clock time from `time.perf_counter`, a single run per size.",
        "",
        "| Quotes | Generate and ingest (s) | Replay and simulate (s) | Comparisons | Candidates |",
        "|---:|---:|---:|---:|---:|",
        *(f"| {q:,} | {b:.2f} | {r:.2f} | {e:,} | {c:,} |" for q, b, r, e, c in rows),
        "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines))
    print(f"written to {args.report}")
    return 0


def add_commands(groups: Any) -> None:
    edge = groups.add_parser("edge", help="cross-venue discrepancy research (simulation only)")
    commands = edge.add_subparsers(dest="command", required=True)

    presets = commands.add_parser("presets", help="list the synthetic scenarios")
    presets.set_defaults(func=_presets)

    run = commands.add_parser("run", help="replay a dataset and write a report")
    run.add_argument("--preset", choices=sorted(PRESETS), default="brief_discrepancy")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--duration", type=float, default=60.0, help="seconds of synthetic data")
    run.add_argument("--rate", type=float, default=20.0, help="synthetic quotes per second")
    run.add_argument("--dataset", type=Path, help="a saved dataset folder, instead of a preset")
    run.add_argument("--config", type=Path, help="JSON file of configuration overrides")
    run.add_argument("--set", action="append", metavar="NAME=VALUE", help="override one parameter")
    run.add_argument("--sensitivity", action="store_true", help="add cost and latency grids")
    run.add_argument("--holdout", action="store_true", help="add a chronological split")
    run.add_argument("--name")
    run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    run.set_defaults(func=_run)

    snapshot = commands.add_parser(
        "snapshot", help="record Kalshi and Polymarket order books (read-only) as a dataset"
    )
    snapshot.add_argument("--polls", type=int, default=1, help="how many times to read the books")
    snapshot.add_argument("--interval", type=float, default=5.0, help="seconds between polls")
    snapshot.add_argument(
        "--allow-fuzzy", action="store_true", help="include fights matched by letter overlap"
    )
    snapshot.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    snapshot.set_defaults(func=_snapshot)

    serve = commands.add_parser("serve", help="run the local API and dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    serve.set_defaults(func=_serve)

    bench = commands.add_parser("benchmark", help="time the engine on large synthetic data")
    bench.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000])
    bench.add_argument("--rate", type=float, default=100.0)
    bench.add_argument("--report", type=Path, default=BENCHMARK_REPORT)
    bench.set_defaults(func=_benchmark)
