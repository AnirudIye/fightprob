import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fightprob.edge.api import create_app
from fightprob.edge.domain import SIMULATION_LABEL
from fightprob.edge.experiment import synthetic_dataset
from fightprob.edge.store import COMPLETED, RUNNING, InvalidTransition, NotFound, Store

Json = dict[str, Any]
SHORT: Json = {"preset": "partial_fill_and_leg_risk", "seed": 42, "duration_seconds": 20}


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path, inline_worker=True))


def _run(client: TestClient, **options: Any) -> tuple[str, str]:
    dataset = client.post("/api/v1/datasets/synthetic", json=SHORT).json()["dataset_id"]
    created = client.post("/api/v1/experiments", json={"dataset_id": dataset} | options)
    assert created.status_code == 202 and created.json()["status"] == "QUEUED"
    return dataset, created.json()["id"]


def test_health_meta_and_dashboard_are_served_locally(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "database": "ok"}
    meta = client.get("/api/v1/meta").json()
    assert meta["label"] == SIMULATION_LABEL and "clean_market" in meta["presets"]
    assert meta["default_config"]["max_quantity"] == "10"
    page = client.get("/")
    assert page.status_code == 200 and "New experiment" in page.text
    assert "http://" not in page.text and "https://" not in page.text  # nothing external
    assert "innerHTML" not in page.text  # API values are written as text, never markup
    assert client.get("/openapi.json").json()["paths"]["/api/v1/experiments"]["post"]


def test_datasets_are_created_listed_and_paginated(client: TestClient) -> None:
    created = client.post("/api/v1/datasets/synthetic", json=SHORT)
    assert created.status_code == 201
    body = created.json()
    assert body["source_type"] == "SYNTHETIC" and body["row_count"] == 400 and body["seed"] == 42
    assert body["sha256"] == synthetic_dataset(SHORT["preset"], 42, duration_seconds=20).sha256
    assert client.post("/api/v1/datasets/synthetic", json=SHORT).json() == body  # same data
    client.post("/api/v1/datasets/synthetic", json=SHORT | {"seed": 7})
    listing = client.get("/api/v1/datasets", params={"limit": 1, "offset": 1}).json()
    assert (listing["total"], len(listing["items"]), listing["limit"]) == (2, 1, 1)
    assert client.get(f"/api/v1/datasets/{body['dataset_id']}").json()["provenance"]["source"]


def test_errors_share_one_shape_and_never_leak_internals(client: TestClient) -> None:
    def check(response: Any, status: int, code: str) -> Json:
        body: Json = response.json()
        assert response.status_code == status and body["code"] == code
        assert set(body) == {"code", "message", "details", "request_id"}
        assert body["request_id"] == response.headers["X-Request-ID"]
        assert "Traceback" not in response.text
        return body

    check(client.get("/api/v1/datasets/nope"), 404, "NOT_FOUND")
    check(client.get("/api/v1/experiments/nope/candidates"), 404, "NOT_FOUND")
    check(client.get("/api/v1/unknown"), 404, "NOT_FOUND")
    check(client.get("/api/v1/datasets", params={"limit": 501}), 400, "INVALID_REQUEST")
    bad = client.post("/api/v1/datasets/synthetic", json={"preset": "free_money"})
    check(bad, 400, "INVALID_REQUEST")
    extra = client.post("/api/v1/datasets/synthetic", json=SHORT | {"api_key": "x"})
    assert "api_key" in check(extra, 400, "INVALID_REQUEST")["details"]
    huge = SHORT | {"duration_seconds": 3600, "event_rate": 1000}
    check(client.post("/api/v1/datasets/synthetic", json=huge), 400, "REQUEST_TOO_LARGE")

    orphan = client.post("/api/v1/experiments", json={"dataset_id": "nope"})
    check(orphan, 404, "NOT_FOUND")
    dataset = client.post("/api/v1/datasets/synthetic", json=SHORT).json()["dataset_id"]
    invalid = client.post(
        "/api/v1/experiments",
        json={"dataset_id": dataset, "config": {"max_quantity": "-1", "leverage": 5}},
    )
    assert set(check(invalid, 400, "INVALID_CONFIG")["details"]) == {"max_quantity", "leverage"}
    assert client.get("/api/v1/experiments").json()["total"] == 0  # nothing half-created


def test_a_run_goes_from_dataset_to_candidates_metrics_and_exports(client: TestClient) -> None:
    _, run_id = _run(client, name="leg risk", sensitivity=True, holdout=True,
                     config={"latency_ms": 100})  # fmt: skip
    run = client.get(f"/api/v1/experiments/{run_id}").json()
    assert (run["status"], run["name"], run["error_code"]) == ("COMPLETED", "leg risk", None)
    assert run["config"]["latency_ms"] == 100 and run["label"] == SIMULATION_LABEL
    assert run["started_at"] <= run["finished_at"]
    metrics = client.get(f"/api/v1/experiments/{run_id}/metrics").json()
    assert metrics["metrics"] == run["metrics"] and metrics["label"] == SIMULATION_LABEL
    assert metrics["definitions"]["fill_rate"]["unit"] == "ratio"
    assert metrics["sensitivity"]["combinations_run"] == 26 and metrics["holdout"]["split_at"]
    flagged = metrics["metrics"]["candidate_observations"]
    assert flagged == 40 and metrics["metrics"]["order_status_counts"]["PARTIAL_FILL"] == 1

    base = f"/api/v1/experiments/{run_id}"
    wanted = {"decision": "COST_ADJUSTED_CANDIDATE"}
    first = client.get(f"{base}/candidates", params=wanted | {"limit": 15}).json()
    second = client.get(f"{base}/candidates", params=wanted | {"limit": 15, "offset": 15}).json()
    assert first["total"] == flagged and len(first["items"]) == 15
    assert first["items"][0]["buy_quote_id"] and first["items"][0]["net_pnl"]  # traceable
    assert first["items"][0]["event_time"] <= second["items"][0]["event_time"]
    assert client.get(f"{base}/candidates", params={"decision": "PROFIT"}).status_code == 400

    summary = client.get(f"{base}/artifacts/summary").json()
    assert summary["metrics"] == run["metrics"] and summary["label"] == SIMULATION_LABEL
    exported = client.get(f"{base}/artifacts/candidates").text
    assert exported.startswith(f"# {SIMULATION_LABEL}")
    assert exported.count(",COST_ADJUSTED_CANDIDATE,") == flagged  # export agrees with the API
    assert SIMULATION_LABEL in client.get(f"{base}/artifacts/report").text
    assert client.get(f"{base}/artifacts/orders").status_code == 400
    listing = client.get("/api/v1/experiments", params={"status": "COMPLETED"}).json()
    assert [item["id"] for item in listing["items"]] == [run_id]
    assert client.get("/api/v1/experiments", params={"status": "DONE"}).status_code == 400


def test_a_changed_artifact_is_refused_not_returned(client: TestClient, tmp_path: Path) -> None:
    _, run_id = _run(client)
    fills = tmp_path / "runs" / run_id / "fills.csv"
    fills.write_text(fills.read_text().replace("BUY", "SELL"))
    response = client.get(f"/api/v1/experiments/{run_id}/artifacts/fills")
    assert (response.status_code, response.json()["code"]) == (409, "ARTIFACT_CORRUPT")
    fills.unlink()
    response = client.get(f"/api/v1/experiments/{run_id}/artifacts/fills")
    assert (response.status_code, response.json()["code"]) == (409, "ARTIFACT_UNAVAILABLE")


def test_a_failing_run_ends_failed_with_a_code_and_keeps_its_inputs(
    client: TestClient, tmp_path: Path
) -> None:
    dataset = client.post("/api/v1/datasets/synthetic", json=SHORT).json()["dataset_id"]
    with sqlite3.connect(tmp_path / "edge.sqlite3") as db:  # corrupt one stored quote
        db.execute(
            "UPDATE quotes SET payload_json = replace(payload_json, '100.0', '100.9') "
            "WHERE id = (SELECT id FROM quotes LIMIT 1)"
        )
    run_id = client.post("/api/v1/experiments", json={"dataset_id": dataset}).json()["id"]
    run = client.get(f"/api/v1/experiments/{run_id}").json()
    assert (run["status"], run["error_code"]) == ("FAILED", "VALUEERROR")
    assert "100.9" not in run["error_message"] and run["config"]["max_quantity"] == "10"
    blocked = client.get(f"/api/v1/experiments/{run_id}/metrics")
    assert (blocked.status_code, blocked.json()["code"]) == (409, "INVALID_STATE")


def test_run_lifecycle_allows_only_its_own_steps_and_survives_a_restart(tmp_path: Path) -> None:
    store = Store(tmp_path / "edge.sqlite3")
    assert store.migrate() == 1 and Store(tmp_path / "edge.sqlite3").healthy()
    dataset = synthetic_dataset("clean_market", 1, duration_seconds=20)
    assert store.add_dataset(dataset) is True and store.add_dataset(dataset) is False
    assert store.load_dataset(dataset.dataset_id).quotes == dataset.quotes
    with pytest.raises(NotFound):
        store.create_experiment("x", "missing", {}, {})
    options = {"sensitivity": False, "holdout": False}
    waiting = store.create_experiment("waiting", dataset.dataset_id, {}, options)["id"]
    stuck = store.create_experiment("stuck", dataset.dataset_id, {}, options)["id"]
    with pytest.raises(InvalidTransition):
        store.transition(waiting, COMPLETED)  # a run cannot finish before it starts
    store.transition(stuck, RUNNING)
    with pytest.raises(InvalidTransition):
        store.transition(stuck, RUNNING)

    restarted = TestClient(create_app(tmp_path, inline_worker=True))  # a new process
    assert restarted.get(f"/api/v1/experiments/{waiting}").json()["status"] == "COMPLETED"
    failed = restarted.get(f"/api/v1/experiments/{stuck}").json()
    assert (failed["status"], failed["error_code"]) == ("FAILED", "WORKER_RESTARTED")


def test_the_background_worker_completes_a_queued_run(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    _, run_id = _run(client)
    deadline = time.monotonic() + 20
    status = "QUEUED"
    while status in ("QUEUED", "RUNNING") and time.monotonic() < deadline:
        status = client.get(f"/api/v1/experiments/{run_id}").json()["status"]
        time.sleep(0.05)
    assert status == "COMPLETED"
    summary = json.loads((tmp_path / "runs" / run_id / "summary.json").read_text())
    assert summary["run_id"] == run_id


def test_out_of_range_values_are_refused_at_the_boundary(client: TestClient) -> None:
    oversized = client.post("/api/v1/datasets/synthetic", json=SHORT | {"seed": 10**30})
    assert (oversized.status_code, oversized.json()["code"]) == (400, "INVALID_REQUEST")
    dataset = client.post("/api/v1/datasets/synthetic", json=SHORT).json()["dataset_id"]
    for config, field in (
        ({"latency_ms": 10**18}, "latency_ms"),
        ({"allow_crossed": "false"}, "allow_crossed"),
        ({"venue_fees": {"X": {"kind": "QUADRATIC", "rate": "NaN"}}}, "venue_fees.X"),
    ):
        refused = client.post("/api/v1/experiments", json={"dataset_id": dataset, "config": config})
        assert (refused.status_code, refused.json()["code"]) == (400, "INVALID_CONFIG")
        assert set(refused.json()["details"]) == {field}
    assert client.get("/api/v1/experiments").json()["total"] == 0
