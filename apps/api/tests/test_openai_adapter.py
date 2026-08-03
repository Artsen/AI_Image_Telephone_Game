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
        self.last_kwargs = None

    def edit(self, **kwargs):
        self.last_kwargs = kwargs
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        if hasattr(outcome, "data"):
            return outcome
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
    assert "moderation" not in images.last_kwargs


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


def test_openai_adapter_captures_request_id_usage_and_settings(tmp_path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(image_bytes())
    response = SimpleNamespace(
        data=[SimpleNamespace(b64_json=base64.b64encode(image_bytes()).decode())],
        _request_id="req_provider_123",
        created=1234,
        usage=SimpleNamespace(
            input_tokens_details=SimpleNamespace(text_tokens=7, image_tokens=11),
            output_tokens_details=SimpleNamespace(image_tokens=13),
            output_tokens=13,
            total_tokens=31,
        ),
    )
    client, images = client_with([response])
    result = OpenAIImageAdapter(lambda _: client).edit(
        source,
        "prompt",
        "gpt-image-2",
        "secret",
        size="1024x1536",
        quality="high",
    )
    assert result.provider_request_id == "req_provider_123"
    assert result.usage.inputTextTokens == 7
    assert result.usage.inputImageTokens == 11
    assert result.usage.outputImageTokens == 13
    assert images.calls == 1


def test_retry_after_is_respected_and_attempts_are_reported(tmp_path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(image_bytes())
    response = httpx.Response(
        429,
        headers={"retry-after": "2", "x-request-id": "req_rate_limit"},
        request=httpx.Request("POST", "https://api.openai.com"),
    )
    failure = openai.RateLimitError("slow down", response=response, body=None)
    client, _ = client_with([failure, image_bytes()])
    sleeps: list[float] = []
    events = []
    OpenAIImageAdapter(lambda _: client, sleep=sleeps.append).edit(
        source, "prompt", "gpt-image-2", "secret", on_attempt=events.append
    )
    assert sleeps == [2]
    assert [event.status.value for event in events] == [
        "running",
        "retrying",
        "running",
        "succeeded",
    ]
    assert events[1].provider_request_id == "req_rate_limit"
    assert events[1].retry_delay_ms == 2000
