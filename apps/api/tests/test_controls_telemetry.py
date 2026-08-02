from __future__ import annotations

import sqlite3
import time

from conftest import InlineRunner, image_bytes
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.repositories.database import Database
from app.services.errors import public_error
from app.services.openai_adapter import GenerationResult, MockImageAdapter


def draft(client: TestClient, iterations: int = 3, budget: int | None = None) -> dict:
    data = {
        "name": "Telemetry, run",
        "prompt": "Keep the instructions visible in the saved snapshot",
        "model": "gpt-image-2",
        "iterations": str(iterations),
        "size": "1024x1024",
        "quality": "medium",
        "outputFormat": "png",
    }
    if budget is not None:
        data["estimatedBudgetMicroUsd"] = str(budget)
    response = client.post(
        "/api/runs",
        files={"image": ("source.png", image_bytes(), "image/png")},
        data=data,
    )
    assert response.status_code == 201
    return response.json()


def wait_for(client: TestClient, run_id: str, status: str) -> dict:
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] == status:
            return run
        time.sleep(0.01)
    raise AssertionError(f"Run did not reach {status}")


class DeferredRunner:
    def submit(self, run_id: str, api_key: str) -> bool:
        return True

    def is_active(self, run_id: str) -> bool:
        return False

    def shutdown(self) -> None:
        pass


class CountingAdapter:
    def __init__(self, fail_first: bool = False) -> None:
        self.calls = 0
        self.fail_first = fail_first

    def edit(self, source, prompt, model, api_key):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise public_error("provider_service", "Temporary provider failure.")
        return GenerationResult(image_bytes(), 0)


def test_queued_run_cancel_is_persistent_and_idempotent(data_dir) -> None:
    app = create_app(
        Settings(image_telephone_data_dir=data_dir, image_telephone_mock_generation=True),
        runner_factory=lambda execute: DeferredRunner(),
    )
    with TestClient(app) as client:
        run = draft(client)
        client.post(f"/api/runs/{run['id']}/start")
        first = client.post(f"/api/runs/{run['id']}/stop")
        second = client.post(f"/api/runs/{run['id']}/stop")
        assert first.status_code == second.status_code == 200
        canceled = client.get(f"/api/runs/{run['id']}").json()
        assert canceled["status"] == "canceled"
        assert canceled["stopReason"] == "userRequested"
        assert canceled["steps"] == []


def test_running_run_stops_after_current_step_and_can_continue(data_dir) -> None:
    app = create_app(
        Settings(image_telephone_data_dir=data_dir),
        MockImageAdapter(delay_ms=100),
    )
    with TestClient(app) as client:
        run = draft(client, 3)
        client.post(f"/api/runs/{run['id']}/start")
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            current = client.get(f"/api/runs/{run['id']}").json()
            if current["steps"] and current["steps"][0]["status"] == "running":
                break
            time.sleep(0.01)
        assert client.post(f"/api/runs/{run['id']}/stop").status_code == 200
        stopped = wait_for(client, run["id"], "canceled")
        assert stopped["completedIterations"] == 1
        assert len(stopped["steps"]) == 1
        continued = client.post(
            f"/api/runs/{run['id']}/continue",
            json={"additionalIterations": 1, "removeBudget": False},
        )
        assert continued.status_code == 202
        completed = wait_for(client, run["id"], "completed")
        assert completed["completedIterations"] == 4


def test_budget_stops_before_next_provider_request(data_dir) -> None:
    adapter = CountingAdapter()
    app = create_app(
        Settings(image_telephone_data_dir=data_dir, openai_api_key="configured"),
        adapter,
        runner_factory=InlineRunner,
    )
    with TestClient(app) as client:
        run = draft(client, 3, budget=53_000)
        client.post(f"/api/runs/{run['id']}/start")
        stopped = client.get(f"/api/runs/{run['id']}").json()
        assert stopped["status"] == "canceled"
        assert stopped["stopReason"] == "estimatedBudgetReached"
        assert stopped["completedIterations"] == 1
        assert adapter.calls == 1


def test_continuation_rejects_budget_below_accumulated_estimate(data_dir) -> None:
    adapter = CountingAdapter()
    app = create_app(
        Settings(image_telephone_data_dir=data_dir, openai_api_key="configured"),
        adapter,
        runner_factory=InlineRunner,
    )
    with TestClient(app) as client:
        run = draft(client, 1)
        client.post(f"/api/runs/{run['id']}/start")
        response = client.post(
            f"/api/runs/{run['id']}/continue",
            json={
                "additionalIterations": 1,
                "estimatedBudgetMicroUsd": 1,
                "removeBudget": False,
            },
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "budget_below_spend"


def test_mock_transient_failure_records_retry_and_zero_cost(data_dir) -> None:
    app = create_app(
        Settings(image_telephone_data_dir=data_dir),
        MockImageAdapter(transient_failures=1),
        runner_factory=InlineRunner,
    )
    with TestClient(app) as client:
        run = draft(client, 1)
        client.post(f"/api/runs/{run['id']}/start")
        completed = client.get(f"/api/runs/{run['id']}").json()
        assert completed["status"] == "completed"
        assert completed["estimatedCostMicroUsd"] == 0
        assert completed["steps"][0]["costBasis"] == "mock"
        assert [attempt["status"] for attempt in completed["steps"][0]["attempts"]] == [
            "retrying",
            "succeeded",
        ]


def test_failed_logical_iteration_retries_same_step_and_exports(data_dir) -> None:
    adapter = CountingAdapter(fail_first=True)
    app = create_app(
        Settings(image_telephone_data_dir=data_dir, openai_api_key="configured"),
        adapter,
        runner_factory=InlineRunner,
    )
    with TestClient(app) as client:
        run = draft(client, 2)
        client.post(f"/api/runs/{run['id']}/start")
        failed = client.get(f"/api/runs/{run['id']}").json()
        assert failed["status"] == "failed"
        step_id = failed["steps"][0]["id"]
        retry = client.post(f"/api/runs/{run['id']}/steps/1/retry")
        assert retry.status_code == 202
        completed = client.get(f"/api/runs/{run['id']}").json()
        assert completed["status"] == "completed"
        assert completed["completedIterations"] == 2
        assert completed["steps"][0]["id"] == step_id
        assert [item["attemptNumber"] for item in completed["steps"][0]["attempts"]] == [1, 2]
        assert client.post(f"/api/runs/{run['id']}/steps/1/retry").status_code == 409

        telemetry = client.get(f"/api/runs/{run['id']}/telemetry").json()
        assert telemetry["totalAttempts"] == 3
        assert telemetry["completedIterations"] == 2
        exported_json = client.get(f"/api/runs/{run['id']}/telemetry.json")
        exported_csv = client.get(f"/api/runs/{run['id']}/telemetry.csv")
        assert "storage_path" not in exported_json.text
        assert "configured" not in exported_json.text
        assert '"Telemetry, run"' in exported_csv.text
        assert "storage_path" not in exported_csv.text


def test_existing_database_migrates_without_losing_run_rows(tmp_path) -> None:
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute(
            """CREATE TABLE runs (id TEXT PRIMARY KEY, name TEXT NOT NULL,
            status TEXT NOT NULL, source_file_name TEXT NOT NULL,
            source_artifact_id TEXT NOT NULL, prompt TEXT NOT NULL, model TEXT NOT NULL,
            requested_iterations INTEGER NOT NULL, completed_iterations INTEGER NOT NULL,
            created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT,
            total_latency_ms INTEGER)"""
        )
        connection.execute(
            """CREATE TABLE steps (id TEXT PRIMARY KEY, run_id TEXT NOT NULL,
            step_index INTEGER NOT NULL, status TEXT NOT NULL, input_artifact_id TEXT NOT NULL,
            output_artifact_id TEXT, model TEXT NOT NULL, prompt_snapshot TEXT NOT NULL,
            latency_ms INTEGER, retry_count INTEGER NOT NULL, error_code TEXT,
            error_message TEXT, created_at TEXT NOT NULL, completed_at TEXT)"""
        )
        connection.execute(
            """CREATE TABLE artifacts (id TEXT PRIMARY KEY, run_id TEXT NOT NULL,
            step_id TEXT, kind TEXT NOT NULL, display_name TEXT NOT NULL,
            media_type TEXT NOT NULL, size_bytes INTEGER NOT NULL, width INTEGER NOT NULL,
            height INTEGER NOT NULL, storage_path TEXT NOT NULL, created_at TEXT NOT NULL)"""
        )
        connection.execute(
            """INSERT INTO runs VALUES ('legacy', 'Legacy', 'draft', 'a.png', 'source',
            'prompt', 'gpt-image-2', 1, 0, '2026-01-01T00:00:00Z', NULL, NULL, 0)"""
        )
    database = Database(path)
    row = database.query_one("SELECT * FROM runs WHERE id = ?", ("legacy",))
    assert row is not None
    assert row["size"] == "auto"
    assert row["pricing_version"] is None
    assert row["lineage_id"] == "lin_legacy"


def test_restart_preserves_stop_request_and_marks_attempt_interrupted(data_dir) -> None:
    settings = Settings(image_telephone_data_dir=data_dir, image_telephone_mock_generation=True)
    first = create_app(settings, runner_factory=lambda execute: DeferredRunner())
    with TestClient(first) as client:
        run = draft(client, 1)
        client.post(f"/api/runs/{run['id']}/start")
        first.state.repository.update(
            "runs",
            run["id"],
            {
                "status": "running",
                "stop_requested_at": "2026-08-02T12:00:00Z",
                "stop_reason": "userRequested",
            },
        )
        first.state.repository.insert(
            "steps",
            {
                "id": "recover-step",
                "run_id": run["id"],
                "step_index": 1,
                "status": "running",
                "input_artifact_id": run["sourceArtifactId"],
                "output_artifact_id": None,
                "model": "gpt-image-2",
                "prompt_snapshot": "prompt",
                "latency_ms": None,
                "retry_count": 0,
                "error_code": None,
                "error_message": None,
                "created_at": "2026-08-02T12:00:00Z",
                "started_at": "2026-08-02T12:00:00Z",
                "completed_at": None,
            },
        )
        first.state.repository.insert(
            "generation_attempts",
            {
                "id": "recover-attempt",
                "step_id": "recover-step",
                "attempt_number": 1,
                "status": "running",
                "started_at": "2026-08-02T12:00:00Z",
                "completed_at": None,
            },
        )
    recovered = create_app(settings, runner_factory=InlineRunner)
    with TestClient(recovered) as client:
        run = client.get(f"/api/runs/{run['id']}").json()
        assert run["status"] == "canceled"
        assert run["stopReason"] == "userRequested"
        assert run["steps"][0]["attempts"][0]["status"] == "failed"
        assert run["steps"][0]["attempts"][0]["errorCode"] == "interrupted"
