from conftest import InlineRunner, image_bytes
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.errors import public_error


class FailingAdapter:
    def edit(self, source, prompt, model, api_key):
        raise public_error("provider_service", "Provider unavailable.")


def test_failed_step_has_no_successful_output(data_dir) -> None:
    client = TestClient(
        create_app(
            Settings(image_telephone_data_dir=data_dir, openai_api_key="configured"),
            FailingAdapter(),
            runner_factory=InlineRunner,
        )
    )
    response = client.post(
        "/api/runs",
        files={"image": ("source.png", image_bytes(), "image/png")},
        data={
            "name": "Failed",
            "prompt": "Prompt",
            "model": "gpt-image-2",
            "iterations": "3",
        },
    )
    assert response.status_code == 201
    assert client.post(f"/api/runs/{response.json()['id']}/start").status_code == 202
    runs = client.get("/api/runs").json()
    assert runs[0]["status"] == "failed"
    assert runs[0]["steps"][0]["outputArtifactId"] is None
    assert len(runs[0]["steps"]) == 1
    assert all(item["kind"] != "generated" for item in runs[0]["artifacts"])
