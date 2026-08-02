from __future__ import annotations

import io
import time

from conftest import InlineRunner, image_bytes
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.services.comparison import calculate_metrics, normalize_image
from app.services.openai_adapter import MockImageAdapter


def create_completed_run(client: TestClient, iterations: int = 2) -> dict:
    draft = client.post(
        "/api/runs",
        files={"image": ("source.png", image_bytes(), "image/png")},
        data={
            "name": "Root sequence",
            "prompt": "Preserve the image",
            "model": "gpt-image-2",
            "iterations": str(iterations),
        },
    ).json()
    client.post(f"/api/runs/{draft['id']}/start")
    return client.get(f"/api/runs/{draft['id']}").json()


def test_branch_copies_source_and_projects_lineage_without_duplicate(
    client: TestClient, data_dir
) -> None:
    parent = create_completed_run(client, 1)
    parent_output = parent["steps"][0]["outputArtifactId"]
    response = client.post(
        f"/api/runs/{parent['id']}/branches",
        json={
            "artifactId": parent_output,
            "name": "Alternate branch",
            "prompt": "Use a different instruction",
            "iterations": 1,
        },
    )
    assert response.status_code == 201
    child = response.json()
    assert child["status"] == "draft"
    assert child["lineageId"] == parent["lineageId"]
    assert child["parentRunId"] == parent["id"]
    assert child["branchSourceArtifactId"] == parent_output
    assert child["branchSourceStepIndex"] == 1
    assert child["prompt"] == "Use a different instruction"
    assert child["sourceArtifactId"] != parent_output
    copied = next((data_dir / "sources").glob(f"{child['sourceArtifactId']}.*"))
    original = client.get(f"/api/artifacts/{parent_output}/content").content
    assert copied.read_bytes() == original

    client.post(f"/api/runs/{child['id']}/start")
    sequence = client.get(
        f"/api/runs/{child['id']}/sequence", params={"scope": "lineagePath"}
    ).json()
    assert [frame["artifactId"] for frame in sequence["frames"][:2]] == [
        parent["sourceArtifactId"],
        parent_output,
    ]
    assert child["sourceArtifactId"] not in [frame["artifactId"] for frame in sequence["frames"]]
    assert len(sequence["frames"]) == 3
    assert sequence["boundaries"][0]["afterFrameIndex"] == 1


def test_parent_deletion_preserves_child_and_branch_snapshot(client: TestClient) -> None:
    parent = create_completed_run(client, 1)
    child = client.post(
        f"/api/runs/{parent['id']}/branches",
        json={"artifactId": parent["sourceArtifactId"], "iterations": 1},
    ).json()
    assert client.delete(f"/api/runs/{parent['id']}").status_code == 200
    restored = client.get(f"/api/runs/{child['id']}").json()
    assert restored["parentRunId"] is None
    assert restored["branchSourceRunIdSnapshot"] == parent["id"]
    assert restored["branchSourceRunNameSnapshot"] == parent["name"]
    sequence = client.get(
        f"/api/runs/{child['id']}/sequence", params={"scope": "lineagePath"}
    ).json()
    assert sequence["complete"] is False
    assert sequence["frames"][0]["artifactId"] == child["sourceArtifactId"]
    assert sequence["warnings"]


def test_nested_branch_projection_keeps_each_boundary_once(client: TestClient) -> None:
    root = create_completed_run(client, 1)
    child = client.post(
        f"/api/runs/{root['id']}/branches",
        json={"artifactId": root["steps"][0]["outputArtifactId"], "iterations": 1},
    ).json()
    client.post(f"/api/runs/{child['id']}/start")
    child = client.get(f"/api/runs/{child['id']}").json()
    grandchild = client.post(
        f"/api/runs/{child['id']}/branches",
        json={"artifactId": child["steps"][0]["outputArtifactId"], "iterations": 1},
    ).json()
    client.post(f"/api/runs/{grandchild['id']}/start")
    sequence = client.get(
        f"/api/runs/{grandchild['id']}/sequence", params={"scope": "lineagePath"}
    ).json()
    assert len(sequence["frames"]) == 4
    assert len({frame["artifactId"] for frame in sequence["frames"]}) == 4
    assert [boundary["afterFrameIndex"] for boundary in sequence["boundaries"]] == [1, 2]


def test_comparison_is_local_deterministic_and_cached(client: TestClient) -> None:
    run = create_completed_run(client, 1)
    before = len(run["steps"][0]["attempts"])
    request = {
        "artifactAId": run["sourceArtifactId"],
        "artifactBId": run["steps"][0]["outputArtifactId"],
    }
    first = client.post("/api/comparisons", json=request).json()
    second = client.post("/api/comparisons", json=request).json()
    assert first["metricVersion"] == "drift-v1"
    assert first["normalizationVersion"] == "contain-512-srgb-gray-v1"
    assert first["normalizedWidth"] == 512
    assert first["metrics"]["driftIndex"] == 0
    assert second["id"] == first["id"]
    assert second["cached"] is True
    after = client.get(f"/api/runs/{run['id']}").json()
    assert len(after["steps"][0]["attempts"]) == before


def test_drift_job_builds_previous_and_source_series(client: TestClient) -> None:
    run = create_completed_run(client, 2)
    job = client.post(f"/api/runs/{run['id']}/drift-analysis").json()
    for _ in range(100):
        job = client.get(f"/api/local-jobs/{job['id']}").json()
        if job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.02)
    assert job["status"] == "completed"
    assert job["completedItems"] == job["totalItems"] == 4
    series = client.get(f"/api/runs/{run['id']}/drift-series").json()
    assert len(series["points"]) == 3
    assert series["points"][0]["previous"] is None
    assert series["points"][1]["previous"]["metrics"]["driftIndex"] == 0
    assert series["points"][2]["source"]["metrics"]["driftIndex"] == 0


def test_metric_directionality_and_contain_normalization() -> None:
    source = Image.new("RGB", (120, 60), "white")
    identical = calculate_metrics(normalize_image(source), normalize_image(source.copy()))
    changed = calculate_metrics(
        normalize_image(source), normalize_image(Image.new("RGB", (60, 120), "black"))
    )
    assert identical.ssim == 1
    assert identical.driftIndex == 0
    assert changed.ssim < identical.ssim
    assert changed.driftIndex > identical.driftIndex
    stream = io.BytesIO()
    normalize_image(source).save(stream, format="PNG")
    assert Image.open(stream).size == (512, 512)


def test_manifest_advertises_local_analysis_capabilities(client: TestClient) -> None:
    capabilities = set(client.get("/api/tool-manifest").json()["capabilities"])
    assert {
        "lineage.branch",
        "lineage.sequence",
        "comparison.local",
        "drift.analysis",
    } <= capabilities


def test_restart_marks_active_local_job_interrupted(data_dir) -> None:
    settings = Settings(image_telephone_data_dir=data_dir, image_telephone_mock_generation=True)
    first = create_app(settings, MockImageAdapter(), runner_factory=InlineRunner)
    with TestClient(first) as first_client:
        run = create_completed_run(first_client, 1)
        first.state.repository.db.execute(
            """INSERT INTO local_jobs (id, run_id, kind, status, total_items,
            completed_items, created_at, started_at) VALUES
            ('interrupted-job', ?, 'driftSeries', 'running', 2, 1, ?, ?)""",
            (run["id"], "2026-08-02T12:00:00Z", "2026-08-02T12:00:01Z"),
        )
    recovered = create_app(settings, MockImageAdapter(), runner_factory=InlineRunner)
    with TestClient(recovered) as recovered_client:
        job = recovered_client.get("/api/local-jobs/interrupted-job").json()
        assert job["status"] == "failed"
        assert "restart" in job["errorMessage"]
