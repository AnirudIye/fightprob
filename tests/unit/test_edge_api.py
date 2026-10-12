from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fightprob.edge.api import create_app
from fightprob.edge.experiment import synthetic_dataset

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
