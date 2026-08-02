from __future__ import annotations

import io
import time
from pathlib import Path
from threading import Lock

from conftest import InlineRunner, image_bytes
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.domain.models import now_iso
from app.main import create_app
from app.services.errors import public_error
from app.services.openai_adapter import GenerationResult


def colored_png(color: tuple[int, int, int]) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (8, 6), color).save(stream, format="PNG")
    return stream.getvalue()


class RecordingAdapter:
    def __init__(self, delay: float = 0, fail_on: int | None = None) -> None:
        self.delay = delay
        self.fail_on = fail_on
        self.calls = 0
        self.inputs: list[bytes] = []
        self.active = 0
        self.max_active = 0
        self.lock = Lock()

    def edit(self, source: Path, prompt: str, model: str, api_key: str) -> GenerationResult:
        with self.lock:
            self.calls += 1
            call = self.calls
            self.inputs.append(source.read_bytes())
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            if self.fail_on == call:
                raise public_error("provider_service", "Provider unavailable.")
            return GenerationResult(colored_png((call, call, call)), retry_count=call % 2)
        finally:
            with self.lock:
                self.active -= 1


def create_draft(client: TestClient, iterations: int = 3) -> dict:
    response = client.post(
        "/api/runs",
        files={"image": ("source.png", image_bytes(), "image/png")},
        data={
            "name": "Lifecycle",
            "prompt": "Replicate",
            "model": "gpt-image-2",
            "iterations": str(iterations),
        },
    )
    assert response.status_code == 201
    return response.json()


def wait_for(client: TestClient, run_id: str, status: str) -> dict:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] == status:
            return run
        time.sleep(0.015)
    raise AssertionError(f"Run did not reach {status}")


def test_steps_are_sequential_and_counters_progress(data_dir) -> None:
    adapter = RecordingAdapter(delay=0.04)
    app = create_app(
        Settings(image_telephone_data_dir=data_dir, openai_api_key="configured"), adapter
    )
    with TestClient(app) as client:
        draft = create_draft(client)
        assert client.post(f"/api/runs/{draft['id']}/start").status_code == 202
        observed_counts: set[int] = set()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            run = client.get(f"/api/runs/{draft['id']}").json()
            observed_counts.add(run["completedIterations"])
            if run["status"] == "completed":
                break
            time.sleep(0.01)
        assert observed_counts.issuperset({0, 1, 2, 3})
        assert adapter.max_active == 1
        assert adapter.inputs[0] == image_bytes()
        assert adapter.inputs[1] == colored_png((1, 1, 1))
        assert adapter.inputs[2] == colored_png((2, 2, 2))
        assert run["totalLatencyMs"] >= 100
        assert sum(step["retryCount"] for step in run["steps"]) == 2


def test_failure_stops_and_continue_uses_last_success(data_dir) -> None:
    adapter = RecordingAdapter(fail_on=2)
    app = create_app(
        Settings(image_telephone_data_dir=data_dir, openai_api_key="configured"),
        adapter,
        runner_factory=InlineRunner,
    )
    with TestClient(app) as client:
        draft = create_draft(client)
        client.post(f"/api/runs/{draft['id']}/start")
        failed = client.get(f"/api/runs/{draft['id']}").json()
        assert failed["status"] == "failed"
        assert failed["completedIterations"] == 1
        assert len(failed["steps"]) == 2
        adapter.fail_on = None
        response = client.post(
            f"/api/runs/{draft['id']}/continue", json={"additionalIterations": 2}
        )
        assert response.status_code == 202
        continued = client.get(f"/api/runs/{draft['id']}").json()
        assert continued["status"] == "completed"
        assert continued["completedIterations"] == 5
        assert adapter.inputs[2] == colored_png((1, 1, 1))


def test_duplicate_continuation_is_rejected(data_dir) -> None:
    adapter = RecordingAdapter(delay=0.08)
    app = create_app(
        Settings(image_telephone_data_dir=data_dir, openai_api_key="configured"), adapter
    )
    with TestClient(app) as client:
        draft = create_draft(client, 1)
        client.post(f"/api/runs/{draft['id']}/start")
        wait_for(client, draft["id"], "completed")
        first = client.post(f"/api/runs/{draft['id']}/continue", json={"additionalIterations": 2})
        second = client.post(f"/api/runs/{draft['id']}/continue", json={"additionalIterations": 2})
        assert first.status_code == 202
        assert second.status_code == 409
        assert second.json()["error"]["code"] == "run_active"


def test_deleting_one_run_preserves_another(data_dir) -> None:
    app = create_app(
        Settings(image_telephone_data_dir=data_dir, image_telephone_mock_generation=True),
        runner_factory=InlineRunner,
    )
    with TestClient(app) as client:
        first = create_draft(client, 1)
        second = create_draft(client, 1)
        client.post(f"/api/runs/{first['id']}/start")
        client.post(f"/api/runs/{second['id']}/start")
        second_run = client.get(f"/api/runs/{second['id']}").json()
        second_paths = [
            app.state.repository.artifact_path(item["id"])[1] for item in second_run["artifacts"]
        ]
        client.delete(f"/api/runs/{first['id']}")
        assert client.get(f"/api/runs/{second['id']}").status_code == 200
        assert all(app.state.storage.resolve(path).exists() for path in second_paths)


def test_startup_marks_interrupted_work_failed_and_preserves_success(data_dir) -> None:
    settings = Settings(
        image_telephone_data_dir=data_dir,
        image_telephone_mock_generation=True,
    )
    first_app = create_app(settings, runner_factory=InlineRunner)
    with TestClient(first_app) as client:
        draft = create_draft(client, 1)
        client.post(f"/api/runs/{draft['id']}/start")
        completed = client.get(f"/api/runs/{draft['id']}").json()
        latest = completed["steps"][0]["outputArtifactId"]
        first_app.state.repository.update(
            "runs",
            draft["id"],
            {"status": "running", "requested_iterations": 2, "completed_at": None},
        )
        first_app.state.repository.insert(
            "steps",
            {
                "id": "interrupted-step",
                "run_id": draft["id"],
                "step_index": 2,
                "status": "running",
                "input_artifact_id": latest,
                "output_artifact_id": None,
                "model": "gpt-image-2",
                "prompt_snapshot": "Replicate",
                "latency_ms": None,
                "retry_count": 0,
                "error_code": None,
                "error_message": None,
                "created_at": now_iso(),
                "started_at": now_iso(),
                "completed_at": None,
            },
        )
    recovered_app = create_app(settings, runner_factory=InlineRunner)
    with TestClient(recovered_app) as client:
        recovered = client.get(f"/api/runs/{draft['id']}").json()
        assert recovered["status"] == "failed"
        assert recovered["completedIterations"] == 1
        assert recovered["steps"][0]["status"] == "completed"
        assert recovered["steps"][1]["status"] == "failed"
        assert recovered["steps"][1]["errorCode"] == "interrupted"
