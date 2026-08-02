from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.services.openai_adapter import MockImageAdapter


class InlineRunner:
    def __init__(self, execute):
        self.execute = execute

    def submit(self, run_id: str, api_key: str) -> bool:
        self.execute(run_id, api_key)
        return True

    def shutdown(self) -> None:
        pass

    def is_active(self, run_id: str) -> bool:
        return False


def image_bytes(image_format: str = "PNG") -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (8, 6), "#7c5cff").save(stream, format=image_format)
    return stream.getvalue()


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def app(data_dir: Path):
    settings = Settings(image_telephone_data_dir=data_dir, image_telephone_mock_generation=True)
    return create_app(settings, MockImageAdapter(), runner_factory=InlineRunner)


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)
