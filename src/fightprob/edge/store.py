"""SQLite storage for datasets, runs and their results. Standard library only.

Every write is one transaction. Queries are parameterised; no SQL is ever built from
request text. The schema changes only through the numbered migrations below.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fightprob.edge.domain import jsonable
from fightprob.edge.experiment import (
    Dataset,
    Run,
    candidate_rows,
    dataset_from_manifest,
    quote_from_json,
)
from fightprob.edge.ingest import checksum

QUEUED, RUNNING, COMPLETED, FAILED = "QUEUED", "RUNNING", "COMPLETED", "FAILED"
TRANSITIONS = {(QUEUED, RUNNING), (RUNNING, COMPLETED), (RUNNING, FAILED), (QUEUED, FAILED)}

MIGRATIONS = [
    """
    CREATE TABLE datasets (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, source_type TEXT NOT NULL,
        created_at TEXT NOT NULL, time_start TEXT, time_end TEXT, row_count INTEGER NOT NULL,
        rejected_count INTEGER NOT NULL, sha256 TEXT NOT NULL, seed INTEGER,
        provenance_json TEXT NOT NULL, manifest_json TEXT NOT NULL
    );
    CREATE TABLE raw_quotes (
        id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id),
        source_key TEXT, raw_payload_json TEXT NOT NULL, source_at TEXT
    );
    CREATE TABLE quotes (
        id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id),
        quote_id TEXT NOT NULL, instrument_id TEXT NOT NULL, venue_id TEXT NOT NULL,
        observed_at TEXT NOT NULL, source_at TEXT, bid_price TEXT, bid_size TEXT,
        ask_price TEXT, ask_size TEXT, currency TEXT NOT NULL, quality_flags TEXT NOT NULL,
        position INTEGER NOT NULL, payload_json TEXT NOT NULL
    );
    CREATE INDEX quotes_by_instrument ON quotes(dataset_id, instrument_id, observed_at);
    CREATE INDEX quotes_by_venue ON quotes(dataset_id, venue_id, observed_at);
    CREATE TABLE experiments (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, dataset_id TEXT NOT NULL REFERENCES datasets(id),
        config_json TEXT NOT NULL, options_json TEXT NOT NULL, status TEXT NOT NULL,
        code_version TEXT, created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
        error_code TEXT, error_message TEXT, summary_json TEXT
    );
    CREATE INDEX experiments_by_status ON experiments(status, created_at);
    CREATE TABLE candidate_observations (
        id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id),
        position INTEGER NOT NULL, event_time TEXT NOT NULL, instrument_id TEXT NOT NULL,
        buy_venue_id TEXT NOT NULL, sell_venue_id TEXT NOT NULL, buy_quote_id TEXT NOT NULL,
        sell_quote_id TEXT NOT NULL, quantity TEXT, gross_pnl TEXT, net_pnl TEXT,
        decision TEXT NOT NULL, order_status TEXT, explanation_json TEXT NOT NULL
    );
    CREATE INDEX candidates_by_time ON candidate_observations(experiment_id, event_time);
    CREATE TABLE fills (
        id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id),
        candidate_id TEXT NOT NULL, venue_id TEXT NOT NULL, side TEXT NOT NULL,
        price TEXT NOT NULL, quantity TEXT NOT NULL, simulated_at TEXT NOT NULL,
        fee TEXT NOT NULL, slippage TEXT NOT NULL, fill_reason TEXT NOT NULL
    );
    CREATE TABLE metric_snapshots (
        id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id),
        metric_name TEXT NOT NULL, value_numeric REAL, value_json TEXT NOT NULL
    );
    CREATE TABLE artifacts (
        id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id),
        artifact_type TEXT NOT NULL, storage_uri TEXT NOT NULL, checksum TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
]


class NotFound(LookupError):
    """No row with that id."""


class InvalidTransition(RuntimeError):
    """A run was asked to move between states it cannot move between."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _loads(row: sqlite3.Row, *names: str) -> dict[str, Any]:
    """A row as a dict, with the named JSON columns decoded and renamed without `_json`."""
    result = dict(row)
    for name in names:
        raw = result.pop(name)
        result[name.removesuffix("_json")] = None if raw is None else json.loads(raw)
    return result


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def migrate(self) -> int:
        """Apply the migrations not yet applied; return the schema version."""
        with self._connection() as db:
            version: int = db.execute("PRAGMA user_version").fetchone()[0]
            for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
                db.executescript(f"BEGIN; {script} PRAGMA user_version = {number}; COMMIT;")
            return len(MIGRATIONS)

    def healthy(self) -> bool:
        try:
            with self._connection() as db:
                db.execute("SELECT 1 FROM datasets LIMIT 1").fetchall()
            return True
        except sqlite3.Error:
            return False

    # Datasets ------------------------------------------------------------------------

    def add_dataset(
        self, dataset: Dataset, raw_records: list[dict[str, Any]] | None = None
    ) -> bool:
        """Store a dataset and its quotes. Returns False if it is already stored."""
        manifest = dataset.manifest()
        with self._connection() as db:
            if db.execute("SELECT 1 FROM datasets WHERE id = ?", (dataset.dataset_id,)).fetchone():
                return False
            db.execute(
                "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    dataset.dataset_id, dataset.name, dataset.source_type.value,
                    manifest["created_at"], manifest["time_start"], manifest["time_end"],
                    dataset.row_count, dataset.rejected_count, dataset.sha256, dataset.seed,
                    json.dumps(manifest["provenance"]), json.dumps(manifest),
                ),
            )  # fmt: skip
            rows = []
            for position, quote in enumerate(dataset.quotes):
                data = jsonable(quote)
                rows.append(
                    (
                        f"{dataset.dataset_id}:{quote.quote_id}", dataset.dataset_id,
                        quote.quote_id, quote.instrument_id, quote.venue_id,
                        data["observed_at"], data["source_at"],
                        data["bid_price"], data["bid_size"], data["ask_price"], data["ask_size"],
                        quote.currency, json.dumps(data["quality_flags"]), position,
                        json.dumps(data, sort_keys=True),
                    )
                )  # fmt: skip
            db.executemany("INSERT INTO quotes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            db.executemany(
                "INSERT INTO raw_quotes VALUES (?, ?, ?, ?, ?)",
                [
                    (str(uuid.uuid4()), dataset.dataset_id, record.get("source_key"),
                     json.dumps(record), record.get("source_at"))
                    for record in raw_records or []
                ],
            )  # fmt: skip
        return True

    def dataset_summary(self, dataset_id: str) -> dict[str, Any]:
        with self._connection() as db:
            row = db.execute(
                "SELECT manifest_json FROM datasets WHERE id = ?", (dataset_id,)
            ).fetchone()
        if row is None:
            raise NotFound(dataset_id)
        summary: dict[str, Any] = json.loads(row["manifest_json"])
        return summary

    def list_datasets(self, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
        with self._connection() as db:
            total = db.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
            rows = db.execute(
                "SELECT id AS dataset_id, name, source_type, created_at, time_start, time_end, "
                "row_count, rejected_count, sha256, seed FROM datasets "
                "ORDER BY created_at DESC, id LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows], total

    def load_dataset(self, dataset_id: str) -> Dataset:
        """The stored dataset with its quotes, checked against its checksum."""
        manifest = self.dataset_summary(dataset_id)
        with self._connection() as db:
            rows = db.execute(
                "SELECT payload_json FROM quotes WHERE dataset_id = ? ORDER BY position",
                (dataset_id,),
            ).fetchall()
        quotes = [quote_from_json(json.loads(row["payload_json"])) for row in rows]
        if checksum(quotes) != manifest["sha256"]:
            raise ValueError(f"stored quotes of {dataset_id} do not match the dataset checksum")
        return dataset_from_manifest(manifest, quotes)

    # Experiments ---------------------------------------------------------------------

    def create_experiment(
        self, name: str, dataset_id: str, config: dict[str, Any], options: dict[str, Any]
    ) -> dict[str, Any]:
        experiment_id = str(uuid.uuid4())
        with self._connection() as db:
            if not db.execute("SELECT 1 FROM datasets WHERE id = ?", (dataset_id,)).fetchone():
                raise NotFound(dataset_id)
            db.execute(
                "INSERT INTO experiments (id, name, dataset_id, config_json, options_json, "
                "status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (experiment_id, name, dataset_id, json.dumps(config), json.dumps(options),
                 QUEUED, _now()),
            )  # fmt: skip
        return self.experiment(experiment_id)

    def experiment(self, experiment_id: str) -> dict[str, Any]:
        with self._connection() as db:
            row = db.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        if row is None:
            raise NotFound(experiment_id)
        return _loads(row, "config_json", "options_json", "summary_json")

    def list_experiments(
        self, limit: int, offset: int, status: str | None = None
    ) -> tuple[list[dict[str, Any]], int]:
        where, values = ("WHERE status = ?", [status]) if status else ("", [])
        with self._connection() as db:
            total = db.execute(f"SELECT COUNT(*) FROM experiments {where}", values).fetchone()[0]
            rows = db.execute(
                "SELECT id, name, dataset_id, status, created_at, started_at, finished_at, "
                f"error_code FROM experiments {where} "
                "ORDER BY created_at DESC, id LIMIT ? OFFSET ?",
                [*values, limit, offset],
            ).fetchall()
        return [dict(row) for row in rows], total

    def transition(self, experiment_id: str, to: str, **fields: str | None) -> None:
        """Move a run to a new state, refusing any step the lifecycle does not allow."""
        stamp = {RUNNING: "started_at", COMPLETED: "finished_at", FAILED: "finished_at"}[to]
        columns = {stamp: _now(), **fields}
        assert set(columns) <= {"started_at", "finished_at", "error_code", "error_message"}
        with self._connection() as db:
            row = db.execute(
                "SELECT status FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
            if row is None:
                raise NotFound(experiment_id)
            if (row["status"], to) not in TRANSITIONS:
                raise InvalidTransition(f"{row['status']} -> {to}")
            assignments = ", ".join(f"{name} = ?" for name in columns)
            db.execute(
                f"UPDATE experiments SET status = ?, {assignments} WHERE id = ?",
                [to, *columns.values(), experiment_id],
            )

    def interrupted(self) -> tuple[list[str], list[str]]:
        """Ids of runs left queued, and of runs left running, by a previous process."""
        with self._connection() as db:
            rows = db.execute(
                "SELECT id, status FROM experiments WHERE status IN (?, ?) ORDER BY created_at",
                (QUEUED, RUNNING),
            ).fetchall()
        return (
            [row["id"] for row in rows if row["status"] == QUEUED],
            [row["id"] for row in rows if row["status"] == RUNNING],
        )

    def save_results(self, run: Run, artifacts: dict[str, tuple[str, str]]) -> None:
        """Store a finished run's summary, candidates, fills, metrics and artifact records."""
        summary = run.summary()
        with self._connection() as db:
            db.execute(
                "UPDATE experiments SET summary_json = ?, code_version = ? WHERE id = ?",
                (json.dumps(summary), run.code_version, run.run_id),
            )
            db.executemany(
                "INSERT INTO candidate_observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        str(uuid.uuid4()), run.run_id, position, row["event_time"],
                        row["instrument_id"], row["buy_venue_id"], row["sell_venue_id"],
                        row["buy_quote_id"], row["sell_quote_id"], row["quantity"],
                        row["gross_pnl"], row["net_pnl"], row["decision"],
                        row["order_status"] or None, json.dumps(row),
                    )
                    for position, row in enumerate(candidate_rows(run))
                ],
            )  # fmt: skip
            db.executemany(
                "INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        f"{run.run_id}:{fill['fill_id']}", run.run_id, fill["observation_id"],
                        fill["venue_id"], fill["side"], fill["price"], fill["quantity"],
                        fill["simulated_at"], fill["fee"], fill["slippage"], fill["fill_reason"],
                    )
                    for fill in (jsonable(f) for f in run.result.fills)
                ],
            )  # fmt: skip
            db.executemany(
                "INSERT INTO metric_snapshots VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        str(uuid.uuid4()), run.run_id, name,
                        float(value) if isinstance(value, int | float) else _as_float(value),
                        json.dumps(value),
                    )
                    for name, value in summary["metrics"].items()
                ],
            )  # fmt: skip
            db.executemany(
                "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (str(uuid.uuid4()), run.run_id, kind, uri, digest, _now())
                    for kind, (uri, digest) in artifacts.items()
                ],
            )

    def candidates(
        self, experiment_id: str, limit: int, offset: int, decision: str | None = None
    ) -> tuple[list[dict[str, Any]], int]:
        self.experiment(experiment_id)  # 404 before an empty page
        where, values = "WHERE experiment_id = ?", [experiment_id]
        if decision:
            where, values = where + " AND decision = ?", [*values, decision]
        with self._connection() as db:
            total = db.execute(
                f"SELECT COUNT(*) FROM candidate_observations {where}", values
            ).fetchone()[0]
            rows = db.execute(
                f"SELECT explanation_json FROM candidate_observations {where} "
                "ORDER BY position LIMIT ? OFFSET ?",
                [*values, limit, offset],
            ).fetchall()
        return [json.loads(row["explanation_json"]) for row in rows], total

    def artifact(self, experiment_id: str, kind: str) -> dict[str, Any]:
        with self._connection() as db:
            row = db.execute(
                "SELECT artifact_type, storage_uri, checksum FROM artifacts "
                "WHERE experiment_id = ? AND artifact_type = ?",
                (experiment_id, kind),
            ).fetchone()
        if row is None:
            raise NotFound(f"{experiment_id}/{kind}")
        return dict(row)


def _as_float(value: Any) -> float | None:
    """A metric as a number where it is one (decimals are stored as strings)."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None
