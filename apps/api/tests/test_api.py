from __future__ import annotations

import io

from conftest import image_bytes
from fastapi.testclient import TestClient
from PIL import Image


def create_run(client: TestClient, filename: str = "sample.png", iterations: int = 1) -> dict:
    response = client.post(
        "/api/runs",
        files={"image": (filename, image_bytes(), "image/png")},
        data={
            "name": "First run",
            "prompt": "Replicate this image faithfully",
            "model": "gpt-image-2",
            "iterations": str(iterations),
        },
    )
    assert response.status_code == 201
    draft = response.json()
    assert draft["status"] == "draft"
    started = client.post(f"/api/runs/{draft['id']}/start")
    assert started.status_code == 202
    return client.get(f"/api/runs/{draft['id']}").json()


def test_health(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"


def test_readiness(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert set(response.json()["checks"]) == {"database", "storage", "configuration", "openaiSdk"}


def test_tool_manifest(client: TestClient) -> None:
    manifest = client.get("/api/tool-manifest").json()
    assert manifest["id"] == "image-telephone"
    assert "artifact.download" in manifest["capabilities"]
    assert {
        "job.cancel",
        "job.retry",
        "telemetry.usage",
        "telemetry.cost",
        "telemetry.export",
        "budget.estimate",
    }.issubset(manifest["capabilities"])


def test_cost_estimate_endpoint_uses_runtime_mock_mode(client: TestClient) -> None:
    response = client.post(
        "/api/cost-estimates",
        json={
            "model": "gpt-image-2",
            "size": "1024x1024",
            "quality": "high",
            "iterations": 10,
        },
    )
    assert response.status_code == 200
    estimate = response.json()
    assert estimate["estimateBasis"] == "mock"
    assert estimate["maximumEstimateMicroUsd"] == 0
    assert estimate["catalog"]["verifiedAt"] == "2026-08-02"


def test_model_configuration_does_not_expose_key(client: TestClient) -> None:
    text = client.get("/api/config").text
    assert '"defaultModel":"gpt-image-2"' in text
    assert '"mockGeneration":true' in text
    assert "apiKey" not in text.replace("apiKeyConfigured", "")


def test_upload_validation(client: TestClient) -> None:
    response = client.post(
        "/api/runs",
        files={"image": ("bad.txt", b"not an image", "text/plain")},
        data={"name": "Bad", "prompt": "Prompt", "model": "gpt-image-2", "iterations": "1"},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_image"
    assert "traceback" not in response.text.lower()


def test_corrupt_png_is_normalized(client: TestClient) -> None:
    response = client.post(
        "/api/runs",
        files={"image": ("bad.png", b"\x89PNG\r\n\x1a\ncorrupt", "image/png")},
        data={"name": "Bad", "prompt": "Prompt", "model": "gpt-image-2", "iterations": "1"},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_image"


def test_run_and_step_persistence(client: TestClient) -> None:
    run = create_run(client)
    restored = client.get(f"/api/runs/{run['id']}").json()
    assert restored["status"] == "completed"
    assert restored["completedIterations"] == 1
    assert restored["steps"][0]["status"] == "completed"
    assert restored["steps"][0]["outputArtifactId"]
    assert len(client.get("/api/runs").json()) == 1


def test_three_steps_chain_each_successful_output(client: TestClient) -> None:
    run = create_run(client, iterations=3)
    assert run["completedIterations"] == 3
    assert [step["index"] for step in run["steps"]] == [1, 2, 3]
    assert run["steps"][0]["inputArtifactId"] == run["sourceArtifactId"]
    assert run["steps"][1]["inputArtifactId"] == run["steps"][0]["outputArtifactId"]
    assert run["steps"][2]["inputArtifactId"] == run["steps"][1]["outputArtifactId"]


def test_continue_appends_steps_to_same_run(client: TestClient) -> None:
    run = create_run(client, iterations=3)
    response = client.post(f"/api/runs/{run['id']}/continue", json={"additionalIterations": 2})
    assert response.status_code == 202
    continued = client.get(f"/api/runs/{run['id']}").json()
    assert continued["id"] == run["id"]
    assert continued["requestedIterations"] == 5
    assert continued["completedIterations"] == 5
    assert continued["steps"][3]["inputArtifactId"] == continued["steps"][2]["outputArtifactId"]


def test_status_steps_and_delete_endpoints(client: TestClient, data_dir) -> None:
    run = create_run(client, iterations=2)
    assert len(client.get(f"/api/runs/{run['id']}/steps").json()) == 2
    status = client.get(f"/api/runs/{run['id']}/status").json()
    assert status["status"] == "completed"
    assert status["progressPercent"] == 100
    stored_files = list((data_dir / "sources").glob("*")) + list((data_dir / "generated").glob("*"))
    response = client.delete(f"/api/runs/{run['id']}")
    assert response.status_code == 200
    assert response.json()["deletedFiles"] == 3
    assert client.get(f"/api/runs/{run['id']}").status_code == 404
    assert all(not path.exists() for path in stored_files)


def test_artifact_content_and_download(client: TestClient) -> None:
    run = create_run(client)
    generated = next(item for item in run["artifacts"] if item["kind"] == "generated")
    content = client.get(generated["url"]).content
    with Image.open(io.BytesIO(content)) as image:
        assert image.format == "PNG"
        assert image.size == (8, 6)
        assert image.convert("RGB").getpixel((0, 0)) == (124, 92, 255)
    response = client.get(generated["downloadUrl"])
    assert "attachment" in response.headers["content-disposition"]


def test_api_key_is_never_persisted_or_returned(client: TestClient, data_dir) -> None:
    secret = "sk-test-do-not-store"
    draft = client.post(
        "/api/runs",
        files={"image": ("sample.png", image_bytes(), "image/png")},
        data={
            "name": "Secret test",
            "prompt": "Prompt",
            "model": "gpt-image-2",
            "iterations": "1",
        },
    )
    response = client.post(
        f"/api/runs/{draft.json()['id']}/start", headers={"X-OpenAI-API-Key": secret}
    )
    assert secret not in draft.text + response.text
    assert secret.encode() not in (data_dir / "image-telephone.sqlite3").read_bytes()
