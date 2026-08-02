from __future__ import annotations

import io

from conftest import image_bytes
from fastapi.testclient import TestClient
from PIL import Image


def create_run(client: TestClient, filename: str = "sample.png") -> dict:
    response = client.post(
        "/api/runs",
        files={"image": (filename, image_bytes(), "image/png")},
        data={
            "name": "First run",
            "prompt": "Replicate this image faithfully",
            "model": "gpt-image-2",
        },
    )
    assert response.status_code == 201
    return response.json()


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


def test_model_configuration_does_not_expose_key(client: TestClient) -> None:
    text = client.get("/api/config").text
    assert '"defaultModel":"gpt-image-2"' in text
    assert "apiKey" not in text.replace("apiKeyConfigured", "")


def test_upload_validation(client: TestClient) -> None:
    response = client.post(
        "/api/runs",
        files={"image": ("bad.txt", b"not an image", "text/plain")},
        data={"name": "Bad", "prompt": "Prompt", "model": "gpt-image-2"},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_image"
    assert "traceback" not in response.text.lower()


def test_corrupt_png_is_normalized(client: TestClient) -> None:
    response = client.post(
        "/api/runs",
        files={"image": ("bad.png", b"\x89PNG\r\n\x1a\ncorrupt", "image/png")},
        data={"name": "Bad", "prompt": "Prompt", "model": "gpt-image-2"},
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
    response = client.post(
        "/api/runs",
        headers={"X-OpenAI-API-Key": secret},
        files={"image": ("sample.png", image_bytes(), "image/png")},
        data={"name": "Secret test", "prompt": "Prompt", "model": "gpt-image-2"},
    )
    assert secret not in response.text
    assert secret.encode() not in (data_dir / "image-telephone.sqlite3").read_bytes()
