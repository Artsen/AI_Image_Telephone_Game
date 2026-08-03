from __future__ import annotations

import time
from pathlib import Path

from conftest import InlineRunner, image_bytes
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.openai_adapter import MockImageAdapter


def completed_run(client: TestClient) -> dict:
    draft = client.post(
        "/api/runs/from-image",
        files={"image": ("source.png", image_bytes(), "image/png")},
        data={
            "name": "Candidate test",
            "prompt": "Preserve the composition",
            "model": "gpt-image-2",
            "iterations": "1",
        },
    ).json()
    assert client.post(f"/api/runs/{draft['id']}/start").status_code == 202
    return client.get(f"/api/runs/{draft['id']}").json()


def create_batch(client: TestClient, run_id: str, count: int = 4) -> dict:
    response = client.post(
        f"/api/runs/{run_id}/candidate-batches",
        json={
            "candidateCount": count,
            "newPhase": {
                "name": "Decision phase",
                "prompt": "Shift the dominant color while preserving structure",
                "requestedSteps": 2,
            },
        },
    )
    assert response.status_code == 202, response.text
    batch = response.json()
    for _ in range(200):
        batch = client.get(f"/api/candidate-batches/{batch['id']}").json()
        if batch["status"] not in {"queued", "running"}:
            return batch
        time.sleep(0.01)
    raise AssertionError("candidate batch did not finish")


def wait_for_run(client: TestClient, run_id: str) -> dict:
    for _ in range(200):
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] not in {"queued", "running"}:
            return run
        time.sleep(0.01)
    raise AssertionError("run did not finish")


def test_candidate_batch_uses_distinct_artifacts_and_pauses_sequence(client: TestClient) -> None:
    run = completed_run(client)
    batch = create_batch(client, run["id"])

    assert batch["status"] == "awaitingSelection"
    assert [item["ordinal"] for item in batch["candidates"]] == [1, 2, 3, 4]
    assert all(item["status"] == "completed" for item in batch["candidates"])
    artifacts = [item["artifact"] for item in batch["candidates"]]
    assert len({item["id"] for item in artifacts}) == 4
    payloads = {client.get(f"/api/artifacts/{item['id']}/content").content for item in artifacts}
    assert len(payloads) == 4

    paused = client.get(f"/api/runs/{run['id']}").json()
    assert paused["status"] == "awaitingSelection"
    assert paused["completedIterations"] == 1
    assert paused["steps"][-1]["executionMode"] == "candidateSet"
    assert paused["steps"][-1]["status"] == "awaitingSelection"
    sequence = client.get(f"/api/runs/{run['id']}/sequence?scope=run").json()
    assert len(sequence["frames"]) == 2


def test_selection_commits_once_and_continues_remaining_steps(client: TestClient) -> None:
    run = completed_run(client)
    batch = create_batch(client, run["id"], 3)
    winner = batch["candidates"][1]
    response = client.post(
        f"/api/candidate-batches/{batch['id']}/select",
        json={"candidateId": winner["id"]},
    )
    assert response.status_code == 200
    assert response.json()["generationQueued"] is True
    finished = wait_for_run(client, run["id"])
    assert finished["completedIterations"] == 3
    assert finished["steps"][1]["outputArtifactId"] == winner["artifactId"]
    assert finished["steps"][1]["costBasis"] == "candidateSet"
    assert finished["steps"][2]["inputArtifactId"] == winner["artifactId"]

    duplicate = client.post(
        f"/api/candidate-batches/{batch['id']}/select",
        json={"candidateId": batch["candidates"][0]["id"]},
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "candidate_selection_invalid"


def test_partial_failure_can_retry_only_missing_slots(app, client: TestClient) -> None:
    app.state.candidate_service.mock_failure_slots = {2}
    run = completed_run(client)
    batch = create_batch(client, run["id"], 3)
    assert batch["status"] == "awaitingSelection"
    assert [item["status"] for item in batch["candidates"]] == [
        "completed",
        "failed",
        "completed",
    ]
    assert batch["errorCode"] == "partial_candidate_set"
    first_attempt_ids = [item["attempts"][0]["id"] for item in batch["candidates"]]

    app.state.candidate_service.mock_failure_slots.clear()
    response = client.post(f"/api/candidate-batches/{batch['id']}/retry")
    assert response.status_code == 202
    retried = create_wait(client, batch["id"])
    assert all(item["status"] == "completed" for item in retried["candidates"])
    assert retried["candidates"][0]["attempts"][0]["id"] == first_attempt_ids[0]
    assert len(retried["candidates"][1]["attempts"]) == 2
    assert retried["candidates"][2]["attempts"][0]["id"] == first_attempt_ids[2]


def test_cancel_stops_before_starting_additional_candidates(app, client: TestClient) -> None:
    app.state.candidate_service.adapter.delay_ms = 100
    run = completed_run(client)
    response = client.post(
        f"/api/runs/{run['id']}/candidate-batches",
        json={
            "candidateCount": 4,
            "newPhase": {
                "name": "Cancel boundary",
                "prompt": "Preserve the image",
                "requestedSteps": 1,
            },
        },
    )
    batch = response.json()
    assert client.post(f"/api/candidate-batches/{batch['id']}/cancel").status_code == 200
    stopped = create_wait(client, batch["id"])
    completed = [item for item in stopped["candidates"] if item["status"] == "completed"]
    canceled = [item for item in stopped["candidates"] if item["status"] == "canceled"]
    assert len(completed) <= 1
    assert canceled
    assert stopped["status"] in {"canceled", "awaitingSelection"}


def create_wait(client: TestClient, batch_id: str) -> dict:
    for _ in range(200):
        batch = client.get(f"/api/candidate-batches/{batch_id}").json()
        if batch["status"] not in {"queued", "running"}:
            return batch
        time.sleep(0.01)
    raise AssertionError("candidate retry did not finish")


def test_candidates_compare_and_promoted_branch_survives_parent_delete(
    client: TestClient,
) -> None:
    run = completed_run(client)
    batch = create_batch(client, run["id"], 2)
    first, second = batch["candidates"]
    comparison = client.post(
        "/api/comparisons",
        json={"artifactAId": first["artifactId"], "artifactBId": second["artifactId"]},
    )
    assert comparison.status_code == 200

    branch = client.post(
        f"/api/candidates/{first['id']}/branches",
        json={"name": "Promoted choice", "prompt": "Continue from this choice", "iterations": 1},
    )
    assert branch.status_code == 201
    child = branch.json()
    assert child["candidateIdSnapshot"] == first["id"]
    assert child["candidateBatchIdSnapshot"] == batch["id"]
    child_source = client.get(f"/api/artifacts/{child['sourceArtifactId']}/content").content

    assert client.delete(f"/api/runs/{run['id']}").status_code == 200
    restored = client.get(f"/api/runs/{child['id']}").json()
    assert restored["parentRunId"] is None
    assert restored["candidateSourceLabel"]
    assert client.get(f"/api/artifacts/{child['sourceArtifactId']}/content").content == child_source


def test_candidate_telemetry_and_selected_export_provenance(client: TestClient) -> None:
    run = completed_run(client)
    batch = create_batch(client, run["id"], 2)
    winner = batch["candidates"][0]
    client.post(
        f"/api/candidate-batches/{batch['id']}/select",
        json={"candidateId": winner["id"]},
    )
    finished = wait_for_run(client, run["id"])

    telemetry = client.get(f"/api/runs/{run['id']}/telemetry").json()
    assert telemetry["candidateBatchCount"] == 1
    assert telemetry["candidateProviderRequests"] == 2
    assert telemetry["candidateBatches"][0]["selectedCandidateId"] == winner["id"]
    csv_text = client.get(f"/api/runs/{run['id']}/telemetry.csv").text
    assert csv_text.count("candidateAttempt") == 2
    assert batch["id"] in csv_text

    export = client.post(
        f"/api/runs/{run['id']}/exports",
        json={"format": "sequenceZip", "sequenceScope": "run"},
    )
    assert export.status_code == 202, export.text
    selected_frame = next(
        frame for frame in export.json()["frames"] if frame["artifactId"] == winner["artifactId"]
    )
    assert selected_frame["candidateBatchIdSnapshot"] == batch["id"]
    assert selected_frame["candidateIdSnapshot"] == winner["id"]
    assert selected_frame["candidateCountSnapshot"] == 2
    assert finished["candidateBatches"][0]["status"] == "resolved"


def test_restart_recovers_paid_candidate_work_without_reissuing(
    app, client: TestClient, data_dir: Path
) -> None:
    run = completed_run(client)
    batch = create_batch(client, run["id"], 2)
    second = batch["candidates"][1]
    db = app.state.repository.db
    db.execute("UPDATE candidate_batches SET status = 'running' WHERE id = ?", (batch["id"],))
    db.execute("UPDATE candidates SET status = 'running' WHERE id = ?", (second["id"],))
    db.execute("UPDATE steps SET status = 'running' WHERE id = ?", (batch["targetStepId"],))
    db.execute("UPDATE runs SET status = 'running' WHERE id = ?", (run["id"],))

    recovered = create_app(
        Settings(image_telephone_data_dir=data_dir, image_telephone_mock_generation=True),
        MockImageAdapter(),
        runner_factory=InlineRunner,
    )
    with TestClient(recovered) as recovered_client:
        restored = recovered_client.get(f"/api/candidate-batches/{batch['id']}").json()
        assert restored["status"] == "awaitingSelection"
        assert restored["candidates"][0]["status"] == "completed"
        assert restored["candidates"][1]["status"] == "failed"
        restored_run = recovered_client.get(f"/api/runs/{run['id']}").json()
        assert restored_run["status"] == "awaitingSelection"
        assert restored_run["phases"][-1]["status"] == "active"
