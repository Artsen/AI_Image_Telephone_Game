from __future__ import annotations

import base64
import io
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import openai
from openai import OpenAI
from PIL import Image

from app.domain.models import ModelCapabilities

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


class OpenAIImageAdapter:
    def __init__(
        self,
        client_factory: Callable[[str], object] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 3,
    ) -> None:
        self.client_factory = client_factory or (lambda key: OpenAI(api_key=key, timeout=120))
        self.sleep = sleep
        self.max_attempts = max_attempts

    def edit(self, source: Path, prompt: str, model: str, api_key: str) -> GenerationResult:
        if model not in {item.id for item in MODELS}:
            raise public_error("validation_error", "The selected image model is not supported.")
        client = self.client_factory(api_key)
        for attempt in range(self.max_attempts):
            try:
                with source.open("rb") as image:
                    response = client.images.edit(
                        model=model,
                        image=image,
                        prompt=prompt,
                        size="auto",
                        quality="medium",
                        output_format="png",
                    )  # type: ignore[attr-defined]
                encoded = response.data[0].b64_json
                if not encoded:
                    raise public_error("provider_service", "OpenAI returned no generated image.")
                return GenerationResult(base64.b64decode(encoded), attempt)
            except AppError:
                raise
            except (openai.AuthenticationError, openai.PermissionDeniedError) as error:
                raise public_error(
                    "provider_authentication", "OpenAI rejected the API credentials."
                ) from error
            except openai.BadRequestError as error:
                raise public_error(
                    "validation_error", "OpenAI rejected the image edit request."
                ) from error
            except openai.RateLimitError as error:
                if attempt + 1 >= self.max_attempts:
                    raise public_error(
                        "rate_limit", "OpenAI rate limits prevented this generation."
                    ) from error
                self._backoff(attempt)
            except (openai.APITimeoutError, openai.APIConnectionError) as error:
                if attempt + 1 >= self.max_attempts:
                    raise public_error(
                        "timeout", "OpenAI did not respond before the retry limit."
                    ) from error
                self._backoff(attempt)
            except openai.APIStatusError as error:
                if error.status_code >= 500 and attempt + 1 < self.max_attempts:
                    self._backoff(attempt)
                    continue
                raise public_error(
                    "provider_service", "OpenAI could not complete the image edit."
                ) from error
            except Exception as error:
                raise public_error(
                    "unknown_failure", "The image generation failed unexpectedly."
                ) from error
        raise public_error("provider_service", "OpenAI could not complete the image edit.")

    def _backoff(self, attempt: int) -> None:
        self.sleep(min(8.0, (2**attempt) + random.uniform(0, 0.25)))


class MockImageAdapter:
    def __init__(self, delay_ms: int = 0) -> None:
        self.delay_ms = delay_ms

    def edit(self, source: Path, prompt: str, model: str, api_key: str) -> GenerationResult:
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000)
        output = io.BytesIO()
        with Image.open(source) as image:
            image.convert("RGBA").save(output, "PNG")
        return GenerationResult(output.getvalue(), 0)
