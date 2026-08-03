from __future__ import annotations

import base64
import sqlite3
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.domain.models import (
    GenerationOperation,
    ImageGenerationSettings,
    SizeMode,
)
from app.repositories.database import Database
from app.services.openai_adapter import ImageGenerationRequest, OpenAIImageAdapter


def prompt_payload(**settings):
    return {
        "name": "Prompt root",
        "initialPrompt": "A red chair in a bright studio",
        "iterationPrompt": "Recreate the previous image faithfully",
        "iterations": 3,
        "settings": {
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
            **settings,
        },
    }


def test_prompt_root_generates_then_edits_without_source(client: TestClient) -> None:
    created = client.post("/api/runs/from-prompt", json=prompt_payload())
    assert created.status_code == 201
    draft = created.json()
    assert draft["originType"] == "textPrompt"
    assert draft["sourceFileName"] is None
    assert draft["sourceArtifactId"] is None
    assert draft["sourceArtifact"] is None

    client.post(f"/api/runs/{draft['id']}/start")
    started = client.get(f"/api/runs/{draft['id']}").json()
    assert started["status"] == "completed"
    assert [step["operation"] for step in started["steps"]] == [
        "generate",
        "edit",
        "edit",
    ]
    assert started["steps"][0]["inputArtifactId"] is None
    assert started["steps"][0]["promptSnapshot"] == draft["initialPrompt"]
    assert started["steps"][1]["inputArtifactId"] == started["steps"][0]["outputArtifactId"]
    assert started["steps"][1]["promptSnapshot"] == draft["iterationPrompt"]

    client.post(
        f"/api/runs/{draft['id']}/continue",
        json={"additionalIterations": 1},
    )
    continued = client.get(f"/api/runs/{draft['id']}").json()
    assert [step["operation"] for step in continued["steps"]] == [
        "generate",
        "edit",
        "edit",
        "edit",
    ]

    first = continued["steps"][0]["outputArtifactId"]
    latest = continued["steps"][-1]["outputArtifactId"]
    assert (
        client.post(
            "/api/comparisons", json={"artifactAId": first, "artifactBId": latest}
        ).status_code
        == 200
    )

    job = client.post(f"/api/runs/{draft['id']}/drift-analysis").json()
    for _ in range(100):
        job = client.get(f"/api/local-jobs/{job['id']}").json()
        if job["status"] in {"completed", "failed"}:
            break
        time.sleep(0.01)
    assert job["status"] == "completed"

    branch = client.post(
        f"/api/runs/{draft['id']}/branches",
        json={"artifactId": latest, "iterations": 1},
    ).json()
    assert branch["originType"] == "branch"
    client.post(f"/api/runs/{branch['id']}/start")
    branch = client.get(f"/api/runs/{branch['id']}").json()
    assert branch["steps"][0]["operation"] == "edit"

    sequence = client.get(f"/api/runs/{draft['id']}/sequence").json()
    assert sequence["includesSourceFrame"] is False
    assert sequence["firstOperation"] == "generate"
    assert sequence["driftBaseline"] == "firstGeneratedFrame"
    assert len(sequence["frames"]) == 4


def test_prompt_mock_is_deterministic_and_respects_jpeg(client: TestClient) -> None:
    payload = prompt_payload(
        outputFormat="jpeg", outputCompression=15, sizeMode="preset", size="1024x1024"
    )
    payload["iterations"] = 1
    first = client.post("/api/runs/from-prompt", json=payload).json()
    second = client.post("/api/runs/from-prompt", json=payload).json()
    client.post(f"/api/runs/{first['id']}/start")
    client.post(f"/api/runs/{second['id']}/start")
    first = client.get(f"/api/runs/{first['id']}").json()
    second = client.get(f"/api/runs/{second['id']}").json()
    left = client.get(f"/api/artifacts/{first['steps'][0]['outputArtifactId']}/content")
    right = client.get(f"/api/artifacts/{second['steps'][0]['outputArtifactId']}/content")
    assert left.headers["content-type"].startswith("image/jpeg")
    assert left.content == right.content


def test_custom_size_constraints_are_returned_as_validation_errors(client: TestClient) -> None:
    payload = prompt_payload(sizeMode="custom", size="1000x1000", width=1000, height=1000)
    response = client.post("/api/runs/from-prompt", json=payload)
    assert response.status_code == 422
    assert "multiples of 16" in response.json()["error"]["message"]


def test_adapter_dispatches_generate_without_image() -> None:
    calls: list[dict[str, object]] = []

    class Images:
        def generate(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                data=[SimpleNamespace(b64_json=base64.b64encode(b"image").decode())]
            )

    client = SimpleNamespace(images=Images())
    request = ImageGenerationRequest(
        operation=GenerationOperation.GENERATE,
        prompt="first prompt",
        settings=ImageGenerationSettings(sizeMode=SizeMode.AUTO),
    )
    result = OpenAIImageAdapter(lambda _: client).generate(request, "secret")
    assert result.image_bytes == b"image"
    assert calls[0]["prompt"] == "first prompt"
    assert calls[0]["moderation"] == "auto"
    assert "image" not in calls[0]


def test_nullable_migration_is_idempotent(tmp_path) -> None:
    path = tmp_path / "nullable.sqlite3"
    Database(path)
    Database(path)
    with sqlite3.connect(path) as connection:
        runs = {row[1]: row for row in connection.execute("PRAGMA table_info(runs)")}
        steps = {row[1]: row for row in connection.execute("PRAGMA table_info(steps)")}
    assert runs["source_artifact_id"][3] == 0
    assert steps["input_artifact_id"][3] == 0
