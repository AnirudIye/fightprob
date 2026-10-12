"""Datasets and runs: build a dataset, replay it under a configuration, save the evidence.

A run is immutable. It records the dataset's checksum, the resolved configuration, the
seed and the code version, so the same inputs can be replayed and compared.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import subprocess
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from typing import Any

from fightprob.edge.detect import Episode
from fightprob.edge.domain import (
    SIMULATION_LABEL,
    ExperimentConfig,
    FeeSchedule,
    Level,
    QualityFlag,
    Quote,
    SourceType,
    jsonable,
    parse_utc,
)
from fightprob.edge.ingest import IngestResult, checksum, normalise
from fightprob.edge.metrics import DEFINITIONS, summarise
from fightprob.edge.simulate import SimulationResult, simulate
from fightprob.edge.synthetic import GENERATOR_VERSION, GroundTruth, generate_dataset

FEE_SCALES = (Decimal(0), Decimal("0.5"), Decimal(1), Decimal(2), Decimal(4))
SLIPPAGE_BPS = (Decimal(0), Decimal(1), Decimal(2), Decimal(5))
LATENCIES_MS = (0, 50, 100, 250, 500, 1000)


class CorruptArtifact(RuntimeError):
    """A stored file no longer matches its recorded checksum."""


@dataclass(frozen=True)
class Dataset:
    dataset_id: str
    name: str
    source_type: SourceType
    created_at: datetime
    time_start: datetime | None
    time_end: datetime | None
    row_count: int
    rejected_count: int
    rejected_counts: dict[str, int]
    sha256: str
    seed: int | None
    provenance: dict[str, Any]
    quotes: list[Quote] = field(repr=False)
    ground_truth: tuple[GroundTruth, ...] | None = None  # None when the data is unlabelled

    def manifest(self) -> dict[str, Any]:
        skipped = {"quotes"}
        fields = [f.name for f in dataclasses.fields(self) if f.name not in skipped]
        manifest: dict[str, Any] = jsonable({name: getattr(self, name) for name in fields})
        return manifest


def build_dataset(
    ingested: IngestResult,
    *,
    dataset_id: str,
    name: str,
    source_type: SourceType,
    provenance: dict[str, Any],
    seed: int | None = None,
    ground_truth: tuple[GroundTruth, ...] | None = None,
    created_at: datetime | None = None,
) -> Dataset:
    quotes = ingested.quotes
    return Dataset(
        dataset_id=dataset_id,
        name=name,
        source_type=source_type,
        created_at=created_at or datetime.now(UTC),
        time_start=quotes[0].observed_at if quotes else None,
        time_end=quotes[-1].observed_at if quotes else None,
        row_count=len(quotes),
        rejected_count=len(ingested.rejections),
        rejected_counts=ingested.rejected_counts,
        sha256=ingested.sha256,
        seed=seed,
        provenance=provenance,
        quotes=quotes,
        ground_truth=ground_truth,
    )


def synthetic_dataset(
    preset: str,
    seed: int = 42,
    start_time: datetime = datetime(2026, 1, 5, 14, 30, tzinfo=UTC),
    duration_seconds: float = 60.0,
    event_rate: float = 20.0,
    **shape: Any,
) -> Dataset:
    """Generate a preset and pass it through ingestion, exactly as real data would be."""
    generated = generate_dataset(preset, seed, start_time, duration_seconds, event_rate, **shape)
    return build_dataset(
        normalise(generated.raw_records, generated.dataset_id),
        dataset_id=generated.dataset_id,
        name=f"synthetic {preset} (seed {seed})",
        source_type=SourceType.SYNTHETIC,
        provenance={
            "source": "fightprob.edge.synthetic",
            "licence": "generated; no third-party data",
            "generator_version": GENERATOR_VERSION,
            "parameters": generated.parameters,
            "labels": "ground-truth intervals assume the default experiment configuration",
        },
        seed=seed,
        ground_truth=generated.ground_truth,
        created_at=start_time,  # a generated dataset is the same whenever it is made
    )


def quote_from_json(row: dict[str, Any]) -> Quote:
    def number(name: str) -> Decimal | None:
        return None if row[name] is None else Decimal(row[name])

    def levels(name: str) -> tuple[Level, ...]:
        return tuple(Level(Decimal(l["price"]), Decimal(l["size"])) for l in row[name])  # noqa: E741

    return Quote(
        quote_id=row["quote_id"],
        dataset_id=row["dataset_id"],
        instrument_id=row["instrument_id"],
        venue_id=row["venue_id"],
        observed_at=parse_utc(row["observed_at"]),
        source_at=None if row["source_at"] is None else parse_utc(row["source_at"]),
        bid_price=number("bid_price"),
        bid_size=number("bid_size"),
        ask_price=number("ask_price"),
        ask_size=number("ask_size"),
        currency=row["currency"],
        sequence_no=row["sequence_no"],
        quality_flags=tuple(QualityFlag(flag) for flag in row["quality_flags"]),
        bid_levels=levels("bid_levels"),
        ask_levels=levels("ask_levels"),
    )


def save_dataset(dataset: Dataset, root: Path) -> Path:
    """Write `manifest.json` and `quotes.jsonl` under root/<dataset_id>/."""
    folder = root / dataset.dataset_id
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "quotes.jsonl").open("w", encoding="utf-8") as handle:
        for quote in dataset.quotes:
            handle.write(json.dumps(jsonable(quote), sort_keys=True) + "\n")
    (folder / "manifest.json").write_text(json.dumps(dataset.manifest(), indent=2) + "\n")
    return folder


def load_dataset(folder: Path) -> Dataset:
    """Read a saved dataset, refusing it if the quotes no longer match the checksum."""
    manifest = json.loads((folder / "manifest.json").read_text())
    with (folder / "quotes.jsonl").open(encoding="utf-8") as handle:
        quotes = [quote_from_json(json.loads(line)) for line in handle if line.strip()]
    if checksum(quotes) != manifest["sha256"]:
        raise CorruptArtifact(f"{folder / 'quotes.jsonl'} does not match its manifest checksum")
    return dataset_from_manifest(manifest, quotes)


def dataset_from_manifest(manifest: dict[str, Any], quotes: list[Quote]) -> Dataset:
    truth = manifest["ground_truth"]
    return Dataset(
        dataset_id=manifest["dataset_id"],
        name=manifest["name"],
        source_type=SourceType(manifest["source_type"]),
        created_at=parse_utc(manifest["created_at"]),
        time_start=quotes[0].observed_at if quotes else None,
        time_end=quotes[-1].observed_at if quotes else None,
        row_count=manifest["row_count"],
        rejected_count=manifest["rejected_count"],
        rejected_counts=manifest["rejected_counts"],
        sha256=manifest["sha256"],
        seed=manifest["seed"],
        provenance=manifest["provenance"],
        quotes=quotes,
        ground_truth=None
        if truth is None
        else tuple(
            GroundTruth(
                t["kind"],
                t["instrument_id"],
                t["buy_venue_id"],
                t["sell_venue_id"],
                parse_utc(t["start"]),
                parse_utc(t["end"]),
            )
            for t in truth
        ),  # fmt: skip
    )


def code_version() -> str:
    """The Git commit of the working tree, where there is one."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
        )
    except OSError:
        return "unknown"
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else "unknown"


@dataclass(frozen=True)
class Run:
    run_id: str
    name: str
    dataset: Dataset
    config: ExperimentConfig
    code_version: str
    created_at: datetime
    completed_at: datetime
    result: SimulationResult = field(repr=False)
    episodes: list[Episode] = field(repr=False)
    metrics: dict[str, Any]
    sensitivity: dict[str, Any] | None = None
    holdout: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        """Everything needed to understand and repeat the run, as plain JSON data."""
        summary: dict[str, Any] = jsonable(
            {
                "label": SIMULATION_LABEL,
                "run_id": self.run_id,
                "name": self.name,
                "application_version": version("fightprob"),
                "code_version": self.code_version,
                "created_at": self.created_at,
                "completed_at": self.completed_at,
                "dataset": self.dataset.manifest(),
                "config": self.config,
                "metrics": self.metrics,
                "metric_definitions": {
                    name: {"unit": unit, "definition": text}
                    for name, (unit, text) in DEFINITIONS.items()
                },
                "episodes": self.episodes,
                "ledger_events": self.result.events,
                "sensitivity": self.sensitivity,
                "holdout": self.holdout,
            }
        )
        return summary


def _measure(
    quotes: Sequence[Quote],
    config: ExperimentConfig,
    truth: Sequence[GroundTruth] | None,
) -> dict[str, Any]:
    result = simulate(quotes, config)
    return summarise(result, result.episodes, truth)


def _scaled_fees(config: ExperimentConfig, scale: Decimal, slippage: Decimal) -> ExperimentConfig:
    return dataclasses.replace(
        config,
        buy_fee_bps=config.buy_fee_bps * scale,
        sell_fee_bps=config.sell_fee_bps * scale,
        slippage_bps_per_leg=slippage,
        venue_fees={
            venue: FeeSchedule(schedule.kind, schedule.rate * scale, schedule.quantum)
            for venue, schedule in config.venue_fees.items()
        },
    )


def sensitivity(dataset: Dataset, config: ExperimentConfig) -> dict[str, Any]:
    """Rerun the dataset across a grid of cost and of latency assumptions."""
    keep = ("candidate_observations", "orders", "fill_rate", "net_simulated_pnl", "max_drawdown")

    def row(changed: ExperimentConfig, **labels: Any) -> dict[str, Any]:
        metrics = _measure(dataset.quotes, changed, dataset.ground_truth)
        return labels | {name: metrics[name] for name in keep}

    costs = [
        row(_scaled_fees(config, scale, slip), fee_scale=scale, slippage_bps_per_leg=slip)
        for scale in FEE_SCALES
        for slip in SLIPPAGE_BPS
    ]
    latency = [
        row(dataclasses.replace(config, latency_ms=delay), latency_ms=delay)
        for delay in LATENCIES_MS
    ]
    return {
        "cost": costs,
        "latency": latency,
        "combinations_run": len(costs) + len(latency),
        "note": "fee_scale multiplies every modelled fee rate; one row per combination, "
        "none selected",
    }


def holdout_split(
    dataset: Dataset, config: ExperimentConfig, development_share: float = 0.7
) -> dict[str, Any] | None:
    """The same frozen configuration on the earlier and the later part of the data."""
    if not dataset.quotes or dataset.time_start is None or dataset.time_end is None:
        return None
    cut = dataset.time_start + (dataset.time_end - dataset.time_start) * development_share
    early = [quote for quote in dataset.quotes if quote.observed_at < cut]
    late = [quote for quote in dataset.quotes if quote.observed_at >= cut]
    # Each part is scored only against the labelled intervals that fall inside it.
    truth = dataset.ground_truth
    before = None if truth is None else [interval for interval in truth if interval.start < cut]
    after = None if truth is None else [interval for interval in truth if interval.end > cut]
    return {
        "split_at": cut,
        "development_share_of_time": development_share,
        "development": _measure(early, config, before),
        "holdout": _measure(late, config, after),
        "note": "chronological split; the configuration was fixed before either part was "
        "replayed, and positions do not carry across the split",
    }


def run_experiment(
    dataset: Dataset,
    config: ExperimentConfig,
    *,
    name: str = "",
    with_sensitivity: bool = False,
    with_holdout: bool = False,
    run_id: str | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Run:
    """Replay a dataset under a configuration. Rerunning makes a new run id, same numbers."""
    created = clock()
    result = simulate(dataset.quotes, config)
    episodes = result.episodes
    return Run(
        run_id=run_id or str(uuid.uuid4()),
        name=name or f"{dataset.dataset_id} run",
        dataset=dataset,
        config=config,
        code_version=code_version(),
        created_at=created,
        result=result,
        episodes=episodes,
        metrics=summarise(result, episodes, dataset.ground_truth),
        sensitivity=sensitivity(dataset, config) if with_sensitivity else None,
        holdout=holdout_split(dataset, config) if with_holdout else None,
        completed_at=clock(),
    )


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(f"# {SIMULATION_LABEL}\n")
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def candidate_rows(run: Run) -> list[dict[str, Any]]:
    """Kept observations with what the simulator then did about each, flat for export."""
    outcomes = {outcome.order.observation_id: outcome for outcome in run.result.orders}
    rows = []
    for observation in run.result.observations:
        row: dict[str, Any] = jsonable(observation)
        row["reason_codes"] = "|".join(row["reason_codes"])
        outcome = outcomes.get(observation.observation_id)
        row["order_id"] = outcome.order.order_id if outcome else ""
        row["order_status"] = outcome.status.value if outcome else ""
        row["order_bought"] = format(outcome.bought, "f") if outcome else ""
        row["order_sold"] = format(outcome.sold, "f") if outcome else ""
        row["order_notes"] = " / ".join(outcome.notes) if outcome else ""
        rows.append(row)
    return rows


ARTIFACTS = {
    "summary": "summary.json",
    "candidates": "candidates.csv",
    "fills": "fills.csv",
    "report": "report.html",
}


def write_artifacts(run: Run, root: Path, report_html: str | None = None) -> dict[str, Path]:
    """Write the run's JSON summary, CSV reports and report under root/<run_id>/.

    Each file's SHA-256 is recorded beside it, so a later change is detectable.
    """
    folder = root / run.run_id
    folder.mkdir(parents=True, exist_ok=False)  # a run is never overwritten
    paths = {name: folder / ARTIFACTS[name] for name in ("summary", "candidates", "fills")}
    if report_html is not None:
        paths["report"] = folder / ARTIFACTS["report"]
        paths["report"].write_text(report_html, encoding="utf-8")
    paths["summary"].write_text(json.dumps(run.summary(), indent=2) + "\n")
    candidates = candidate_rows(run)
    observation_fields = (
        [f.name for f in dataclasses.fields(run.result.observations[0])]
        if (run.result.observations)
        else ["observation_id"]
    )
    order_fields = ["order_id", "order_status", "order_bought", "order_sold", "order_notes"]
    _write_csv(paths["candidates"], candidates, [*observation_fields, *order_fields])
    fills: list[dict[str, Any]] = [jsonable(fill) for fill in run.result.fills]
    fill_fields = (
        [f.name for f in dataclasses.fields(run.result.fills[0])] if fills else ["fill_id"]
    )
    _write_csv(paths["fills"], fills, fill_fields)
    sums = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    paths["checksums"] = folder / "checksums.json"
    paths["checksums"].write_text(json.dumps(sums, indent=2) + "\n")
    return paths


def read_artifact(folder: Path, name: str) -> bytes:
    """An artifact's bytes, refused if they no longer match the recorded checksum."""
    sums = json.loads((folder / "checksums.json").read_text())
    content = (folder / ARTIFACTS[name]).read_bytes()
    if hashlib.sha256(content).hexdigest() != sums[name]:
        raise CorruptArtifact(f"{folder / ARTIFACTS[name]} does not match its recorded checksum")
    return content
