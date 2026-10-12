"""REST API over the engine. Local use; simulation only, with no endpoint that trades.

    fightprob edge serve          # http://127.0.0.1:8000, docs at /docs

Finance calculations stay in the engine modules. This file validates input, moves runs
through their lifecycle and returns stored results.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from fightprob.edge.domain import SIMULATION_LABEL, ConfigError, Decision, ExperimentConfig
from fightprob.edge.experiment import ARTIFACTS, run_experiment, synthetic_dataset, write_artifacts
from fightprob.edge.metrics import DEFINITIONS
from fightprob.edge.report import render
from fightprob.edge.store import (
    COMPLETED,
    FAILED,
    QUEUED,
    RUNNING,
    InvalidTransition,
    NotFound,
    Store,
)
from fightprob.edge.synthetic import PRESETS

MAX_PAGE = 500
MAX_SYNTHETIC_QUOTES = 200_000
MEDIA = {"summary": "application/json", "candidates": "text/csv", "fills": "text/csv",
         "report": "text/html"}  # fmt: skip
log = logging.getLogger("fightprob.edge.api")

Limit = Annotated[int, Query(ge=1, le=MAX_PAGE, description="page size, at most 500")]
Offset = Annotated[int, Query(ge=0)]


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


class SyntheticRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"example": {"preset": "brief_discrepancy", "seed": 42}}
    )
    preset: str
    seed: int = Field(42, ge=0, le=2**32 - 1)
    duration_seconds: float = Field(60.0, ge=20, le=86_400)
    event_rate: float = Field(20.0, gt=0, le=1000)


class ExperimentRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "name": "brief-discrepancy-baseline",
                "dataset_id": "brief_discrepancy-seed42-b9b72db1",
                "config": {"max_quantity": "10", "buy_fee_bps": "2", "latency_ms": 100},
                "sensitivity": True,
                "holdout": False,
            }
        },
    )
    name: str = Field("", max_length=200)
    dataset_id: str = Field(min_length=1, max_length=200)
    config: dict[str, Any] = Field(default_factory=dict)
    sensitivity: bool = False
    holdout: bool = False


class Worker:
    """Runs queued experiments one at a time, in a thread or inline for tests."""

    def __init__(self, store: Store, artifact_root: Path, *, inline: bool = False) -> None:
        self.store, self.artifact_root, self.inline = store, artifact_root, inline
        self.jobs: queue.Queue[str] = queue.Queue()
        if not inline:
            threading.Thread(target=self._loop, name="edge-worker", daemon=True).start()

    def recover(self) -> None:
        """After a restart: fail what was mid-run, and pick the queue back up."""
        queued, running = self.store.interrupted()
        for experiment_id in running:
            self.store.transition(
                experiment_id, FAILED, error_code="WORKER_RESTARTED",
                error_message="the worker stopped while this run was in progress",
            )  # fmt: skip
        for experiment_id in queued:
            self.submit(experiment_id)

    def submit(self, experiment_id: str) -> None:
        if self.inline:
            self.run(experiment_id)
        else:
            self.jobs.put(experiment_id)

    def _loop(self) -> None:
        while True:
            self.run(self.jobs.get())

    def run(self, experiment_id: str) -> None:
        started = time.perf_counter()
        self.store.transition(experiment_id, RUNNING)
        try:
            record = self.store.experiment(experiment_id)
            dataset = self.store.load_dataset(record["dataset_id"])
            run = run_experiment(
                dataset,
                ExperimentConfig.from_json(record["config"]),
                name=record["name"],
                with_sensitivity=record["options"]["sensitivity"],
                with_holdout=record["options"]["holdout"],
                run_id=experiment_id,
            )
            paths = write_artifacts(run, self.artifact_root, render(run))
            stored = {
                kind: (str(path), hashlib.sha256(path.read_bytes()).hexdigest())
                for kind, path in paths.items()
                if kind in ARTIFACTS
            }
            self.store.save_results(run, stored)
            self.store.transition(experiment_id, COMPLETED)
            _event("run_completed", experiment_id=experiment_id, dataset_id=dataset.dataset_id,
                   duration_ms=round((time.perf_counter() - started) * 1000))  # fmt: skip
        except Exception as error:  # noqa: BLE001 - a failed run must end FAILED, whatever broke
            # The class name is the code; the message may hold data, so it stays in the log.
            log.exception("run %s failed", experiment_id)
            self.store.transition(
                experiment_id, FAILED, error_code=type(error).__name__.upper(),
                error_message="the run failed; see the server log for details",
            )  # fmt: skip


def _event(event: str, **fields: Any) -> None:
    """One structured log line. Payloads and secrets are never passed in."""
    log.info(json.dumps({"event": event, "component": "edge.api", **fields}))


def _page(items: list[dict[str, Any]], total: int, limit: int, offset: int) -> dict[str, Any]:
    return {"items": items, "total": total, "limit": limit, "offset": offset}


def create_app(root: Path, *, inline_worker: bool = False) -> FastAPI:
    """The application over one data folder: `root/edge.sqlite3` and `root/runs/`."""
    store = Store(root / "edge.sqlite3")
    worker = Worker(store, root / "runs", inline=inline_worker)
    worker.recover()
    app = FastAPI(
        title="fightprob edge",
        version="1",
        description=f"Cross-venue discrepancy research. {SIMULATION_LABEL}.",
    )

    def failure(
        request: Request, status: int, code: str, message: str, details: Any = None
    ) -> JSONResponse:
        body = {"code": code, "message": message, "details": details,
                "request_id": getattr(request.state, "request_id", None)}  # fmt: skip
        return JSONResponse(body, status_code=status)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = str(uuid.uuid4())
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 - never let a stack trace reach the browser
            log.exception("unhandled error on %s", request.url.path)
            response = failure(request, 500, "INTERNAL_ERROR", "unexpected server error")
        response.headers["X-Request-ID"] = request.state.request_id
        _event("request", request_id=request.state.request_id, method=request.method,
               path=request.url.path, status=response.status_code,
               duration_ms=round((time.perf_counter() - started) * 1000, 1))  # fmt: skip
        return response

    @app.exception_handler(ApiError)
    async def api_error(request: Request, error: ApiError) -> JSONResponse:
        return failure(request, error.status, error.code, error.message, error.details)

    @app.exception_handler(NotFound)
    async def not_found(request: Request, error: NotFound) -> JSONResponse:
        return failure(request, 404, "NOT_FOUND", "no such dataset, run or artifact")

    @app.exception_handler(InvalidTransition)
    async def bad_transition(request: Request, error: InvalidTransition) -> JSONResponse:
        return failure(request, 409, "INVALID_STATE", f"run cannot move {error}")

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        fields = {".".join(str(part) for part in e["loc"][1:]) or e["loc"][0]: e["msg"]
                  for e in error.errors()}  # fmt: skip
        return failure(request, 400, "INVALID_REQUEST", "the request failed validation", fields)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
        code = "NOT_FOUND" if error.status_code == 404 else "HTTP_ERROR"
        return failure(request, error.status_code, code, str(error.detail))

    @app.get("/health")
    def health() -> JSONResponse:
        ok = store.healthy()
        body = {"status": "ok" if ok else "unhealthy", "database": "ok" if ok else "unavailable"}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/api/v1/meta")
    def meta() -> dict[str, Any]:
        """What the dashboard needs to label things: presets, defaults, definitions."""
        return {
            "label": SIMULATION_LABEL,
            "presets": sorted(PRESETS),
            "default_config": ExperimentConfig().to_json(),
            "decisions": [decision.value for decision in Decision],
            "metric_definitions": {
                name: {"unit": unit, "definition": text}
                for name, (unit, text) in DEFINITIONS.items()
            },
        }

    @app.get("/api/v1/datasets")
    def list_datasets(limit: Limit = 50, offset: Offset = 0) -> dict[str, Any]:
        return _page(*store.list_datasets(limit, offset), limit, offset)

    @app.post("/api/v1/datasets/synthetic", status_code=201)
    def create_synthetic(body: SyntheticRequest) -> dict[str, Any]:
        if body.preset not in PRESETS:
            raise ApiError(400, "INVALID_REQUEST", "unknown preset", {"preset": sorted(PRESETS)})
        if body.duration_seconds * body.event_rate > MAX_SYNTHETIC_QUOTES:
            raise ApiError(
                400, "REQUEST_TOO_LARGE",
                f"duration x event rate may not exceed {MAX_SYNTHETIC_QUOTES:,} quotes",
            )  # fmt: skip
        try:
            dataset = synthetic_dataset(
                body.preset, body.seed, duration_seconds=body.duration_seconds,
                event_rate=body.event_rate,
            )  # fmt: skip
        except ValueError as error:
            raise ApiError(400, "INVALID_REQUEST", str(error)) from None
        created = store.add_dataset(dataset)
        _event("dataset_stored", dataset_id=dataset.dataset_id, accepted=dataset.row_count,
               rejected=dataset.rejected_count, new=created)  # fmt: skip
        return store.dataset_summary(dataset.dataset_id)

    @app.get("/api/v1/datasets/{dataset_id}")
    def get_dataset(dataset_id: str) -> dict[str, Any]:
        return store.dataset_summary(dataset_id)

    @app.post("/api/v1/experiments", status_code=202)
    def create_experiment(body: ExperimentRequest) -> dict[str, Any]:
        store.dataset_summary(body.dataset_id)  # unknown dataset: 404, and nothing is created
        try:
            config = ExperimentConfig.from_json(body.config)
        except ConfigError as error:
            raise ApiError(400, error.code, "invalid configuration", error.errors) from None
        record = store.create_experiment(
            body.name or f"{body.dataset_id} run", body.dataset_id, config.to_json(),
            {"sensitivity": body.sensitivity, "holdout": body.holdout},
        )  # fmt: skip
        worker.submit(record["id"])
        return {"id": record["id"], "status": QUEUED, "config": record["config"],
                "dataset_id": body.dataset_id, "name": record["name"]}  # fmt: skip

    @app.get("/api/v1/experiments")
    def list_experiments(
        limit: Limit = 50,
        offset: Offset = 0,
        status: Annotated[str | None, Query(pattern="^(QUEUED|RUNNING|COMPLETED|FAILED)$")] = None,
    ) -> dict[str, Any]:
        return _page(*store.list_experiments(limit, offset, status), limit, offset)

    @app.get("/api/v1/experiments/{experiment_id}")
    def get_experiment(experiment_id: str) -> dict[str, Any]:
        record = store.experiment(experiment_id)
        summary = record.pop("summary") or {}
        record["metrics"] = summary.get("metrics")
        record["label"] = SIMULATION_LABEL
        return record

    @app.get("/api/v1/experiments/{experiment_id}/candidates")
    def get_candidates(
        experiment_id: str,
        limit: Limit = 50,
        offset: Offset = 0,
        decision: Annotated[str | None, Query(max_length=40)] = None,
    ) -> dict[str, Any]:
        if decision is not None and decision not in {d.value for d in Decision}:
            raise ApiError(400, "INVALID_REQUEST", "unknown decision", {"decision": decision})
        return _page(*store.candidates(experiment_id, limit, offset, decision), limit, offset)

    @app.get("/api/v1/experiments/{experiment_id}/metrics")
    def get_metrics(experiment_id: str) -> dict[str, Any]:
        record = store.experiment(experiment_id)
        if record["status"] != COMPLETED:
            raise ApiError(409, "INVALID_STATE", f"run is {record['status']}, not COMPLETED")
        summary = record["summary"]
        return {
            "label": SIMULATION_LABEL,
            "metrics": summary["metrics"],
            "definitions": summary["metric_definitions"],
            "episodes": summary["episodes"],
            "sensitivity": summary["sensitivity"],
            "holdout": summary["holdout"],
        }

    @app.get("/api/v1/experiments/{experiment_id}/artifacts/{kind}")
    def get_artifact(experiment_id: str, kind: str) -> Response:
        store.experiment(experiment_id)
        if kind not in MEDIA:
            raise ApiError(400, "INVALID_REQUEST", "unknown artifact type", {"kind": sorted(MEDIA)})
        record = store.artifact(experiment_id, kind)
        try:
            content = Path(record["storage_uri"]).read_bytes()
        except OSError:
            raise ApiError(409, "ARTIFACT_UNAVAILABLE", "the artifact file is missing") from None
        if hashlib.sha256(content).hexdigest() != record["checksum"]:
            raise ApiError(409, "ARTIFACT_CORRUPT", "the artifact no longer matches its checksum")
        return Response(content, media_type=MEDIA[kind])

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")

    return app
