from __future__ import annotations

import base64
from types import SimpleNamespace

import httpx
import openai
import pytest
from conftest import image_bytes

from app.services.errors import AppError
from app.services.openai_adapter import OpenAIImageAdapter


class Images:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def edit(self, **kwargs):
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(data=[SimpleNamespace(b64_json=base64.b64encode(outcome).decode())])


def client_with(outcomes):
    images = Images(outcomes)
    return SimpleNamespace(images=images), images


def test_openai_adapter_success(tmp_path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(image_bytes())
    client, images = client_with([image_bytes()])
    result = OpenAIImageAdapter(lambda _: client).edit(source, "prompt", "gpt-image-2", "secret")
    assert result.image_bytes == image_bytes()
    assert result.retry_count == 0
    assert images.calls == 1


def test_openai_adapter_retries_transient_failure(tmp_path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(image_bytes())
    transient = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))
    client, images = client_with([transient, image_bytes()])
    result = OpenAIImageAdapter(lambda _: client, sleep=lambda _: None).edit(
        source, "prompt", "gpt-image-2", "secret"
    )
    assert result.retry_count == 1
    assert images.calls == 2


def test_openai_adapter_does_not_retry_permanent_failure(tmp_path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(image_bytes())
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com"))
    failure = openai.AuthenticationError("bad key", response=response, body=None)
    client, images = client_with([failure])
    with pytest.raises(AppError) as caught:
        OpenAIImageAdapter(lambda _: client, sleep=lambda _: None).edit(
            source, "prompt", "gpt-image-2", "secret"
        )
    assert caught.value.code == "provider_authentication"
    assert images.calls == 1
