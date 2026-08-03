from __future__ import annotations

import base64
import io
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageOps

from app.domain.models import (
    AcceptPromptImprovementRequest,
    CreatePromptImprovementRequest,
    PromptAssistantCapabilities,
    PromptDisposition,
    PromptImprovement,
    PromptImprovementResult,
    PromptImprovementStatus,
    PromptPurpose,
    PromptUsageTelemetry,
    StepStatus,
    now_iso,
)
from app.repositories.prompts import PromptImprovementRepository
from app.repositories.runs import RunRepository

from .errors import AppError, public_error
from .prompt_pricing import TEXT_PRICING_VERSION, prompt_cost
from .storage import StorageService

PROMPT_DOCS_VERIFIED_AT = "2026-08-03"
INITIAL_TEMPLATE_VERSION = "prompt-initial-v1"
ITERATION_TEMPLATE_VERSION = "prompt-iteration-v1"

INITIAL_INSTRUCTIONS = """Rewrite the user's idea as one strong standalone image-generation prompt.
Preserve the central subject, action, setting, mood, and requested style. Add composition,
lighting, visual hierarchy, and camera guidance only where useful. Do not invent unsupported
text, branding, people, objects, or narrative details. Do not mention prompt engineering.
Return only the requested structured result."""

ITERATION_INSTRUCTIONS = """Rewrite the user's instruction as one relative transformation
applied incrementally to the current image. State what changes and what must remain stable.
Preserve camera, composition, background, lighting, identity, and colors unless the user asks
to change them. Respect prior phase direction, including reversals. Do not recreate the scene
from scratch or describe a whole multi-step sequence. Do not claim to inspect an image unless
image context is supplied. Return only the requested structured result."""


@dataclass
class ProviderPromptResult:
    result: PromptImprovementResult | None
    resolved_model: str | None
    request_id: str | None
    usage: PromptUsageTelemetry
    refusal: str | None = None


class PromptProvider(Protocol):
    def improve(
        self,
        *,
        api_key: str,
        model: str,
        reasoning_effort: str,
        maximum_output_tokens: int,
        instructions: str,
        user_text: str,
        image_data_url: str | None,
    ) -> ProviderPromptResult: ...


class OpenAIResponsesPromptProvider:
    def improve(
        self,
        *,
        api_key: str,
        model: str,
        reasoning_effort: str,
        maximum_output_tokens: int,
        instructions: str,
        user_text: str,
        image_data_url: str | None,
    ) -> ProviderPromptResult:
        from openai import OpenAI

        content: list[dict[str, object]] = [{"type": "input_text", "text": user_text}]
        if image_data_url:
            content.append({"type": "input_image", "image_url": image_data_url, "detail": "low"})
        client = OpenAI(api_key=api_key, max_retries=0)
        response = client.responses.parse(
            model=model,
            instructions=instructions,
            input=[{"role": "user", "content": content}],
            text_format=PromptImprovementResult,
            reasoning={"effort": reasoning_effort},
            max_output_tokens=maximum_output_tokens,
            tools=[],
            store=False,
            timeout=60,
        )
        usage = _usage(response)
        parsed = response.output_parsed
        refusal = None
        if parsed is None:
            refusal = _refusal(response) or "The model declined to improve this prompt."
        return ProviderPromptResult(
            result=parsed,
            resolved_model=getattr(response, "model", None),
            request_id=getattr(response, "_request_id", None),
            usage=usage,
            refusal=refusal,
        )


class PromptAssistantService:
    def __init__(
        self,
        repository: PromptImprovementRepository,
        runs: RunRepository,
        storage: StorageService,
        environment_api_key: str | None,
        model: str,
        reasoning_effort: str,
        maximum_output_tokens: int,
        context_maximum_edge: int,
        maximum_retries: int,
        mock: bool,
        provider: PromptProvider | None = None,
    ) -> None:
        self.repository = repository
        self.runs = runs
        self.storage = storage
        self.environment_api_key = environment_api_key
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.maximum_output_tokens = maximum_output_tokens
        self.context_maximum_edge = context_maximum_edge
        self.maximum_retries = maximum_retries
        self.mock = mock
        self.provider = provider or OpenAIResponsesPromptProvider()

    def capabilities(self) -> PromptAssistantCapabilities:
        return PromptAssistantCapabilities(
            available=self.mock or bool(self.environment_api_key) or True,
            model=self.model,
            contextMaximumEdge=self.context_maximum_edge,
            documentationVerifiedAt=PROMPT_DOCS_VERIFIED_AT,
            mock=self.mock,
        )

    def improve(
        self, request: CreatePromptImprovementRequest, temporary_key: str | None
    ) -> PromptImprovement:
        run = self._trusted_run(request)
        image = self._context_image(request, run)
        identifier = uuid.uuid4().hex
        created_at = now_iso()
        template = (
            INITIAL_TEMPLATE_VERSION
            if request.purpose is PromptPurpose.INITIAL_GENERATION
            else ITERATION_TEMPLATE_VERSION
        )
        if self.mock:
            try:
                provider_result, retries = self._mock_result(request)
                provider_error = None
            except AppError as error:
                provider_result = ProviderPromptResult(None, "mock", None, PromptUsageTelemetry())
                retries = 0
                provider_error = error
            latency = 0
        else:
            api_key = temporary_key or self.environment_api_key
            if not api_key:
                raise public_error(
                    "missing_api_key", "Configure OPENAI_API_KEY or enter a temporary key."
                )
            started = time.monotonic()
            try:
                provider_result, retries = self._call_with_retries(api_key, request, run, image)
                provider_error = None
            except AppError as error:
                provider_result = ProviderPromptResult(
                    None, self.model, None, PromptUsageTelemetry()
                )
                retries = self.maximum_retries
                provider_error = error
            latency = round((time.monotonic() - started) * 1000)
        status = (
            PromptImprovementStatus.REFUSED
            if provider_result.refusal
            else PromptImprovementStatus.SUCCEEDED
            if provider_result.result
            else PromptImprovementStatus.FAILED
        )
        cost = 0 if self.mock else prompt_cost(provider_result.usage)
        result = provider_result.result
        return self.repository.create(
            {
                "id": identifier,
                "run_id": request.runId,
                "phase_id": request.phaseId,
                "purpose": request.purpose.value,
                "style": request.style.value,
                "original_prompt": request.originalPrompt.strip(),
                "improved_prompt": result.improvedPrompt if result else None,
                "accepted_prompt": None,
                "result_json": result.model_dump_json() if result else None,
                "context_artifact_id": request.contextArtifactId if image else None,
                "included_image_context": int(bool(image)),
                "model": self.model,
                "resolved_model": provider_result.resolved_model,
                "template_version": template,
                "provider_request_id": provider_result.request_id,
                "input_tokens": provider_result.usage.inputTokens,
                "cached_input_tokens": provider_result.usage.cachedInputTokens,
                "image_input_tokens": provider_result.usage.imageInputTokens,
                "output_tokens": provider_result.usage.outputTokens,
                "reasoning_tokens": provider_result.usage.reasoningTokens,
                "total_tokens": provider_result.usage.totalTokens,
                "estimated_cost_micro_usd": cost,
                "pricing_version": TEXT_PRICING_VERSION,
                "latency_ms": latency,
                "retry_count": retries,
                "status": status.value,
                "disposition": PromptDisposition.PENDING.value,
                "refusal_message": provider_result.refusal,
                "error_code": provider_error.code if provider_error else None,
                "error_message": provider_error.safe_message if provider_error else None,
                "mock": int(self.mock),
                "created_at": created_at,
                "accepted_at": None,
                "rejected_at": None,
            }
        )

    def accept(
        self, improvement_id: str, request: AcceptPromptImprovementRequest
    ) -> PromptImprovement:
        result = self.repository.accept(
            improvement_id,
            request.targetType,
            request.targetRunId,
            request.targetPhaseId,
            request.acceptedPrompt.strip(),
        )
        errors = {
            "missing": ("not_found", "The prompt improvement was not found."),
            "unavailable": ("prompt_unavailable", "Only successful suggestions can be used."),
            "purpose": ("purpose_mismatch", "This suggestion does not match the target prompt."),
            "target_missing": ("not_found", "The prompt target was not found."),
            "immutable": ("phase_immutable", "The target prompt is no longer editable."),
            "rejected": ("prompt_rejected", "A rejected suggestion cannot be accepted."),
        }
        if result in errors:
            code, message = errors[result]
            raise public_error(code, message)
        item = self.repository.get(improvement_id)
        assert item is not None
        return item

    def reject(self, improvement_id: str) -> PromptImprovement:
        result = self.repository.reject(improvement_id)
        if result == "missing":
            raise public_error("not_found", "The prompt improvement was not found.")
        if result == "accepted":
            raise public_error("prompt_accepted", "An accepted suggestion cannot be rejected.")
        item = self.repository.get(improvement_id)
        assert item is not None
        return item

    def delete(self, improvement_id: str) -> bool:
        if not self.repository.delete(improvement_id):
            raise public_error("not_found", "The prompt improvement was not found.")
        return True

    def _trusted_run(self, request: CreatePromptImprovementRequest):
        run = self.runs.get(request.runId) if request.runId else None
        if request.runId and run is None:
            raise public_error("not_found", "The requested run was not found.")
        if request.phaseId and not run:
            raise public_error("validation_error", "A phase context requires a run.")
        if request.phaseId and not self.runs.phase(request.runId or "", request.phaseId):
            raise public_error("not_found", "The requested phase was not found in this run.")
        return run

    def _context_image(self, request: CreatePromptImprovementRequest, run) -> str | None:
        if not request.includeImageContext:
            return None
        if request.purpose is PromptPurpose.INITIAL_GENERATION:
            raise public_error(
                "context_not_allowed", "Initial-generation prompt assistance cannot use an image."
            )
        if not run or not request.contextArtifactId:
            raise public_error("context_required", "Choose a successful run frame as context.")
        artifact = self.runs.artifact_row(request.contextArtifactId)
        if artifact is None or artifact["run_id"] != run.id:
            raise public_error(
                "context_not_owned", "The context frame does not belong to this run."
            )
        if artifact["kind"] == "generated":
            step = next(
                (item for item in run.steps if item.outputArtifactId == request.contextArtifactId),
                None,
            )
            if step is None or step.status is not StepStatus.COMPLETED:
                raise public_error(
                    "context_invalid", "Only successful frames can be used as context."
                )
        stored = self.runs.artifact_path(request.contextArtifactId)
        assert stored is not None
        return self._encode_context(self.storage.resolve(stored[1]))

    def _encode_context(self, path: Path) -> str:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((self.context_maximum_edge, self.context_maximum_edge))
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=82, optimize=True)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    def _call_with_retries(self, api_key, request, run, image):
        transient = _transient_errors()
        user_text = self._user_text(request, run, bool(image))
        instructions = (
            INITIAL_INSTRUCTIONS
            if request.purpose is PromptPurpose.INITIAL_GENERATION
            else ITERATION_INSTRUCTIONS
        )
        for attempt in range(self.maximum_retries + 1):
            try:
                return (
                    self.provider.improve(
                        api_key=api_key,
                        model=self.model,
                        reasoning_effort=self.reasoning_effort,
                        maximum_output_tokens=self.maximum_output_tokens,
                        instructions=instructions,
                        user_text=user_text,
                        image_data_url=image,
                    ),
                    attempt,
                )
            except transient as error:
                if attempt >= self.maximum_retries:
                    raise public_error(
                        "prompt_provider_unavailable",
                        "Prompt assistance is temporarily unavailable. "
                        "Your prompt was not changed.",
                    ) from error
                time.sleep(0.2 * (2**attempt))
            except Exception as error:
                raise public_error(
                    "prompt_provider_error",
                    "Prompt assistance failed. Your prompt was not changed.",
                ) from error
        raise AssertionError("unreachable")

    def _user_text(self, request, run, included_image: bool) -> str:
        lines = [
            f"Purpose: {request.purpose.value}",
            f"Improvement style: {request.style.value}",
            f"Original prompt: {request.originalPrompt.strip()}",
            f"Image context supplied: {'yes' if included_image else 'no'}",
        ]
        if run:
            lines.extend(
                [
                    f"Run origin: {run.originType.value}",
                    f"Completed provider operations: {run.completedIterations}",
                    "Ordered phases: "
                    + "; ".join(
                        f"{phase.ordinal}. {phase.name}: {phase.prompt[:500]}"
                        for phase in run.phases[-6:]
                    ),
                ]
            )
        return "\n".join(lines)

    def _mock_result(self, request):
        original = request.originalPrompt.strip()
        if "[mock-refusal]" in original:
            return ProviderPromptResult(
                None, None, None, PromptUsageTelemetry(), "Mock refusal."
            ), 0
        if "[mock-failure]" in original:
            raise public_error("prompt_provider_error", "Mock prompt assistance failed.")
        retry_count = 1 if "[mock-transient]" in original else 0
        original = original.replace("[mock-transient]", "").strip()
        if request.purpose is PromptPurpose.INITIAL_GENERATION:
            improved = (
                f"{original.rstrip('.')} in a clear composition with deliberate lighting "
                "and visual hierarchy."
            )
            summary = "Clarified the standalone visual description while preserving the concept."
        else:
            improved = (
                f"Incrementally {original.rstrip('.')}. Preserve the existing subject identity, "
                "camera, composition, background, lighting, and unaffected colors."
            )
            summary = "Converted the request into a controlled relative edit."
        result = PromptImprovementResult(
            improvedPrompt=improved,
            summary=summary,
            preservedIntent=[original],
            assumptions=[],
            warnings=[],
        )
        return ProviderPromptResult(result, "mock", None, PromptUsageTelemetry()), retry_count


def _usage(response) -> PromptUsageTelemetry:
    usage = getattr(response, "usage", None)
    if usage is None:
        return PromptUsageTelemetry()
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    return PromptUsageTelemetry(
        inputTokens=getattr(usage, "input_tokens", None),
        cachedInputTokens=getattr(input_details, "cached_tokens", None),
        outputTokens=getattr(usage, "output_tokens", None),
        reasoningTokens=getattr(output_details, "reasoning_tokens", None),
        totalTokens=getattr(usage, "total_tokens", None),
    )


def _refusal(response) -> str | None:
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            refusal = getattr(content, "refusal", None)
            if refusal:
                return "The model declined to improve this prompt."
    return None


def _transient_errors() -> tuple[type[Exception], ...]:
    from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

    return (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
