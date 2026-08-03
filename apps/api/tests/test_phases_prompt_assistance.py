from __future__ import annotations

from fastapi.testclient import TestClient


def settings() -> dict[str, object]:
    return {
        "model": "gpt-image-2",
        "quality": "auto",
        "sizeMode": "auto",
        "size": "auto",
        "width": None,
        "height": None,
        "outputFormat": "png",
        "outputCompression": None,
        "background": "auto",
        "moderation": "auto",
    }


def phase_run(client: TestClient, start: bool = False) -> dict:
    response = client.post(
        "/api/runs/from-prompt",
        json={
            "name": "Two directions",
            "initialPrompt": "A glass house beside a lake",
            "iterationPrompt": "",
            "iterations": 1,
            "phases": [
                {
                    "name": "Winter",
                    "prompt": "Incrementally add snow while preserving the house",
                    "requestedSteps": 2,
                },
                {
                    "name": "Thaw",
                    "prompt": "Incrementally melt the snow while preserving composition",
                    "requestedSteps": 2,
                },
            ],
            "settings": settings(),
        },
    )
    assert response.status_code == 201
    run = response.json()
    if start:
        assert client.post(f"/api/runs/{run['id']}/start").status_code == 202
        run = client.get(f"/api/runs/{run['id']}").json()
    return run


def test_prompt_origin_phase_ranges_snapshots_and_projection(client: TestClient) -> None:
    run = phase_run(client, start=True)
    assert run["requestedIterations"] == 5
    assert run["steps"][0]["operation"] == "generate"
    assert run["steps"][0]["phaseId"] is None
    assert [step["phaseStepIndex"] for step in run["steps"]] == [None, 1, 2, 1, 2]
    assert [step["phaseNameSnapshot"] for step in run["steps"]] == [
        None,
        "Winter",
        "Winter",
        "Thaw",
        "Thaw",
    ]
    assert [phase["status"] for phase in run["phases"]] == ["completed", "completed"]

    sequence = client.get(f"/api/runs/{run['id']}/sequence?scope=run").json()
    assert [item["beforeFrameIndex"] for item in sequence["phaseBoundaries"]] == [1, 3]
    assert sequence["frames"][1]["phaseBoundaryBefore"] is True

    telemetry = client.get(f"/api/runs/{run['id']}/telemetry").json()
    assert telemetry["phaseCount"] == 2
    assert telemetry["completedPhases"] == 2
    csv = client.get(f"/api/runs/{run['id']}/telemetry.csv").text
    assert "phaseNameSnapshot" in csv
    assert "Winter" in csv


def test_planned_phase_edit_delete_and_revision_conflict(client: TestClient) -> None:
    run = phase_run(client)
    first, second = run["phases"]
    updated = client.patch(
        f"/api/runs/{run['id']}/phases/{second['id']}",
        json={
            "name": "Spring thaw",
            "prompt": "Melt the snow slowly",
            "requestedSteps": 3,
            "expectedRevision": second["revision"],
        },
    )
    assert updated.status_code == 200
    assert updated.json()["revision"] == 2
    conflict = client.patch(
        f"/api/runs/{run['id']}/phases/{second['id']}",
        json={"name": "Stale", "expectedRevision": 1},
    )
    assert conflict.status_code == 409
    deleted = client.delete(f"/api/runs/{run['id']}/phases/{first['id']}")
    assert deleted.status_code == 200
    remaining = client.get(f"/api/runs/{run['id']}/phases").json()
    assert remaining[0]["ordinal"] == 1
    assert remaining[0]["startStepIndex"] == 2


def test_prompt_assistance_requires_acceptance_and_persists_outcomes(
    client: TestClient,
) -> None:
    run = phase_run(client)
    phase = run["phases"][0]
    original = phase["prompt"]
    improved = client.post(
        "/api/prompt-improvements",
        json={
            "purpose": "iterationEdit",
            "style": "controlled",
            "originalPrompt": original,
            "runId": run["id"],
            "phaseId": phase["id"],
        },
    )
    assert improved.status_code == 201
    item = improved.json()
    assert item["status"] == "succeeded"
    assert item["disposition"] == "pending"
    assert item["mock"] is True
    assert item["improvedPrompt"] != original
    assert client.get(f"/api/runs/{run['id']}").json()["phases"][0]["prompt"] == original

    accepted = client.post(
        f"/api/prompt-improvements/{item['id']}/accept",
        json={
            "targetType": "plannedPhase",
            "targetRunId": run["id"],
            "targetPhaseId": phase["id"],
            "acceptedPrompt": item["improvedPrompt"],
        },
    )
    assert accepted.status_code == 200
    assert accepted.json()["disposition"] == "accepted"
    assert (
        client.get(f"/api/runs/{run['id']}").json()["phases"][0]["prompt"] == item["improvedPrompt"]
    )

    failed = client.post(
        "/api/prompt-improvements",
        json={
            "purpose": "iterationEdit",
            "style": "faithful",
            "originalPrompt": "[mock-failure] preserve the scene",
            "runId": run["id"],
            "phaseId": phase["id"],
        },
    )
    assert failed.status_code == 201
    assert failed.json()["status"] == "failed"
    assert failed.json()["errorCode"] == "prompt_provider_error"
    records = client.get(f"/api/runs/{run['id']}/prompt-improvements").json()["items"]
    assert len(records) == 2
    assert "base64" not in failed.text.lower()


def test_prompt_phase_operation_limit_is_enforced(client: TestClient) -> None:
    response = client.post(
        "/api/runs/from-prompt",
        json={
            "initialPrompt": "A red circle",
            "iterations": 1,
            "phases": [{"name": "Too long", "prompt": "Change it", "requestedSteps": 50}],
            "settings": settings(),
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "operation_limit"
