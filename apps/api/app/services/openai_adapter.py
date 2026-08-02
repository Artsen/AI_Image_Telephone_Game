from __future__ import annotations

import base64
import io
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import openai
from openai import OpenAI
from PIL import Image

from app.domain.models import AttemptStatus, ModelCapabilities, UsageTelemetry, now_iso

from .errors import AppError, public_error

MODELS = [
    ModelCapabilities(
        id="gpt-image-2",
        label="GPT Image 2",
        deprecated=False,
        supportsEditing=True,
        supportsMask=True,
        supportsPartialImages=False,
        supportedSizes=["auto", "1024x1024", "1024x1536", "1536x1024"],
        supportedQualities=["auto", "low", "medium", "high"],
        supportedFormats=["png", "jpeg", "webp"],
    )
]


@dataclass(frozen=True)
class GenerationResult:
    image_bytes: bytes
    retry_count: int
    provider_request_id: str | None = None
    resolved_model: str | None = None
    provider_created_at: int | None = None
    usage: UsageTelemetry = field(default_factory=UsageTelemetry)


@dataclass(frozen=True)
class AttemptEvent:
    attempt_number: int
    status: AttemptStatus
    occurred_at: str
    latency_ms: int | None = None
    provider_request_id: str | None = None
    provider_status_code: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    retry_delay_ms: int | None = None
    retry_reason: str | None = None


class OpenAIImageAdapter:
    def __init__(
        self,
        client_factory: Callable[[str], object] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 3,
        maximum_total_retry_delay_seconds: float = 20,
    ) -> None:
        self.client_factory = client_factory or (
            lambda key: OpenAI(api_key=key, timeout=120, max_retries=0)
        )
        self.sleep = sleep
        self.max_attempts = max_attempts
        self.maximum_total_retry_delay_seconds = maximum_total_retry_delay_seconds

    def edit(
        self,
        source: Path,
        prompt: str,
        model: str,
        api_key: str,
        size: str = "auto",
        quality: str = "medium",
        output_format: str = "png",
        on_attempt: Callable[[AttemptEvent], None] | None = None,
    ) -> GenerationResult:
        if model not in {item.id for item in MODELS}:
            raise public_error("validation_error", "The selected image model is not supported.")
        client = self.client_factory(api_key)
        total_retry_delay = 0.0
        for attempt in range(self.max_attempts):
            number = attempt + 1
            started = time.monotonic()
            self._emit(on_attempt, AttemptEvent(number, AttemptStatus.RUNNING, now_iso()))
            try:
                with source.open("rb") as image:
                    response = client.images.edit(
                        model=model,
                        image=image,
                        prompt=prompt,
                        size=size,
                        quality=quality,
                        output_format=output_format,
                    )  # type: ignore[attr-defined]
                encoded = response.data[0].b64_json
                if not encoded:
                    raise public_error("provider_service", "OpenAI returned no generated image.")
                request_id = getattr(response, "_request_id", None)
                latency = round((time.monotonic() - started) * 1000)
                self._emit(
                    on_attempt,
                    AttemptEvent(
                        number,
                        AttemptStatus.SUCCEEDED,
                        now_iso(),
                        latency_ms=latency,
                        provider_request_id=request_id,
                    ),
                )
                return GenerationResult(
                    base64.b64decode(encoded),
                    attempt,
                    request_id,
                    self._optional(response, "model"),
                    self._optional(response, "created"),
                    self._usage(response),
                )
            except AppError as error:
                self._emit_failure(on_attempt, number, started, error.code, error.safe_message)
                raise
            except (openai.AuthenticationError, openai.PermissionDeniedError) as error:
                self._emit_failure(
                    on_attempt,
                    number,
                    started,
                    "provider_authentication",
                    "OpenAI rejected the API credentials.",
                    error,
                )
                raise public_error(
                    "provider_authentication", "OpenAI rejected the API credentials."
                ) from error
            except openai.BadRequestError as error:
                self._emit_failure(
                    on_attempt,
                    number,
                    started,
                    "validation_error",
                    "OpenAI rejected the image edit request.",
                    error,
                )
                raise public_error(
                    "validation_error", "OpenAI rejected the image edit request."
                ) from error
            except openai.RateLimitError as error:
                if number >= self.max_attempts:
                    self._emit_failure(
                        on_attempt, number, started, "rate_limit", "Retry limit reached.", error
                    )
                    raise public_error(
                        "rate_limit", "OpenAI rate limits prevented this generation."
                    ) from error
                delay = self._retry_delay(error, attempt, total_retry_delay)
                total_retry_delay += delay
                self._emit_retry(on_attempt, number, started, error, delay, "rateLimit")
                self.sleep(delay)
            except (openai.APITimeoutError, openai.APIConnectionError) as error:
                if number >= self.max_attempts:
                    self._emit_failure(
                        on_attempt, number, started, "timeout", "Retry limit reached.", error
                    )
                    raise public_error(
                        "timeout", "OpenAI did not respond before the retry limit."
                    ) from error
                delay = self._retry_delay(error, attempt, total_retry_delay)
                total_retry_delay += delay
                self._emit_retry(on_attempt, number, started, error, delay, "connection")
                self.sleep(delay)
            except openai.APIStatusError as error:
                if error.status_code >= 500 and number < self.max_attempts:
                    delay = self._retry_delay(error, attempt, total_retry_delay)
                    total_retry_delay += delay
                    self._emit_retry(on_attempt, number, started, error, delay, "provider5xx")
                    self.sleep(delay)
                    continue
                self._emit_failure(
                    on_attempt,
                    number,
                    started,
                    "provider_service",
                    "OpenAI could not complete the image edit.",
                    error,
                )
                raise public_error(
                    "provider_service", "OpenAI could not complete the image edit."
                ) from error
            except Exception as error:
                self._emit_failure(
                    on_attempt,
                    number,
                    started,
                    "unknown_failure",
                    "The image generation failed unexpectedly.",
                    error,
                )
                raise public_error(
                    "unknown_failure", "The image generation failed unexpectedly."
                ) from error
        raise public_error("provider_service", "OpenAI could not complete the image edit.")

    def _retry_delay(self, error: Exception, attempt: int, elapsed: float) -> float:
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {}) or {}
        retry_after = headers.get("retry-after-ms")
        guided = float(retry_after) / 1000 if retry_after else None
        if guided is None:
            retry_after = headers.get("retry-after")
            try:
                guided = float(retry_after) if retry_after else None
            except (TypeError, ValueError):
                guided = None
        proposed = guided if guided is not None else (2**attempt) + random.uniform(0, 0.25)
        return max(0, min(8.0, proposed, self.maximum_total_retry_delay_seconds - elapsed))

    @staticmethod
    def _emit(callback: Callable[[AttemptEvent], None] | None, event: AttemptEvent) -> None:
        if callback:
            callback(event)

    def _emit_failure(
        self,
        callback: Callable[[AttemptEvent], None] | None,
        number: int,
        started: float,
        code: str,
        message: str,
        error: Exception | None = None,
    ) -> None:
        self._emit(
            callback,
            AttemptEvent(
                number,
                AttemptStatus.FAILED,
                now_iso(),
                latency_ms=round((time.monotonic() - started) * 1000),
                provider_request_id=getattr(error, "request_id", None),
                provider_status_code=getattr(error, "status_code", None),
                error_code=code,
                error_message=message,
            ),
        )

    def _emit_retry(
        self,
        callback: Callable[[AttemptEvent], None] | None,
        number: int,
        started: float,
        error: Exception,
        delay: float,
        reason: str,
    ) -> None:
        self._emit(
            callback,
            AttemptEvent(
                number,
                AttemptStatus.RETRYING,
                now_iso(),
                latency_ms=round((time.monotonic() - started) * 1000),
                provider_request_id=getattr(error, "request_id", None),
                provider_status_code=getattr(error, "status_code", None),
                error_code=reason,
                error_message="OpenAI returned a transient error; retry scheduled.",
                retry_delay_ms=round(delay * 1000),
                retry_reason=reason,
            ),
        )

    @staticmethod
    def _optional(value: object, field: str):
        return getattr(value, field, None)

    @classmethod
    def _usage(cls, response: object) -> UsageTelemetry:
        usage = cls._optional(response, "usage")
        details = cls._optional(usage, "input_tokens_details") if usage else None
        output_details = cls._optional(usage, "output_tokens_details") if usage else None
        return UsageTelemetry(
            inputTextTokens=cls._optional(details, "text_tokens"),
            inputImageTokens=cls._optional(details, "image_tokens"),
            outputImageTokens=cls._optional(output_details, "image_tokens")
            or cls._optional(usage, "output_tokens"),
            totalTokens=cls._optional(usage, "total_tokens"),
        )


class MockImageAdapter:
    def __init__(
        self, delay_ms: int = 0, transient_failures: int = 0, permanent_failure: bool = False
    ) -> None:
        self.delay_ms = delay_ms
        self.transient_failures = transient_failures
        self.permanent_failure = permanent_failure
        self.calls = 0

    def edit(
        self,
        source: Path,
        prompt: str,
        model: str,
        api_key: str,
        size: str = "auto",
        quality: str = "medium",
        output_format: str = "png",
        on_attempt: Callable[[AttemptEvent], None] | None = None,
    ) -> GenerationResult:
        retry_count = 0
        for attempt_number in range(1, self.transient_failures + 2):
            self.calls += 1
            started = time.monotonic()
            self._notify(on_attempt, attempt_number, AttemptStatus.RUNNING, started)
            if self.delay_ms:
                time.sleep(self.delay_ms / 1000)
            if self.permanent_failure:
                self._notify(on_attempt, attempt_number, AttemptStatus.FAILED, started)
                raise public_error("mock_failure", "Mock generation was configured to fail.")
            if attempt_number <= self.transient_failures:
                retry_count += 1
                if on_attempt:
                    on_attempt(
                        AttemptEvent(
                            attempt_number,
                            AttemptStatus.RETRYING,
                            now_iso(),
                            latency_ms=round((time.monotonic() - started) * 1000),
                            error_code="mock_transient",
                            error_message="Mock transient failure; retry scheduled.",
                            retry_delay_ms=10,
                            retry_reason="mockTransient",
                        )
                    )
                time.sleep(0.01)
                continue
            break
        output = io.BytesIO()
        with Image.open(source) as image:
            image.convert("RGBA").save(output, "PNG")
        self._notify(on_attempt, attempt_number, AttemptStatus.SUCCEEDED, started)
        return GenerationResult(output.getvalue(), retry_count)

    @staticmethod
    def _notify(
        callback: Callable[[AttemptEvent], None] | None,
        attempt_number: int,
        status: AttemptStatus,
        started: float,
    ) -> None:
        if callback:
            callback(
                AttemptEvent(
                    attempt_number,
                    status,
                    now_iso(),
                    latency_ms=(
                        round((time.monotonic() - started) * 1000)
                        if status is not AttemptStatus.RUNNING
                        else None
                    ),
                )
            )
