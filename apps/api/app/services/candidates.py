from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from app.domain.models import (
    AttemptStatus,
    CandidateBatch,
    CandidateBatchStatus,
    CandidateEstimate,
    CandidateEstimateRequest,
    CandidateNewPhaseRequest,
    CandidateStatus,
    CostBasis,
    CreateCandidateBatchRequest,
    FrameReference,
    GenerationOperation,
    PhaseStatus,
    PromptPurpose,
    Run,
    RunOriginType,
    RunStatus,
    SelectCandidateResponse,
    StepExecutionMode,
    StepStatus,
    now_iso,
)
from app.repositories.candidates import CandidateRepository
from app.repositories.prompts import PromptImprovementRepository
from app.repositories.runs import RunRepository

from .errors import AppError, public_error
from .openai_adapter import (
    AttemptEvent,
    GenerationResult,
    ImageGenerationRequest,
    MockImageAdapter,
)
from .pricing import PricingService, format_micro_usd
from .storage import StorageService

MAX_CANDIDATES_PER_BATCH = 4
CANDIDATE_SETTINGS_SCHEMA_VERSION = "image-telephone-generation-settings-v1"
DOCUMENTATION_VERIFIED_AT = "2026-08-03"


class CandidateBatchRunner:
    def __init__(self, execute: Callable[[str, str], None], max_workers: int = 1) -> None:
        self.execute = execute
        self.executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="candidate-batch"
        )
        self._scheduled: set[str] = set()
        self._lock = threading.Lock()

    def submit(self, batch_id: str, api_key: str) -> bool:
        with self._lock:
            if batch_id in self._scheduled:
                return False
            self._scheduled.add(batch_id)
        self.executor.submit(self._run, batch_id, api_key)
        return True

    def _run(self, batch_id: str, api_key: str) -> None:
        try:
            self.execute(batch_id, api_key)
        finally:
            with self._lock:
                self._scheduled.discard(batch_id)

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


class CandidateBatchService:
    def __init__(
        self,
        repository: RunRepository,
        candidates: CandidateRepository,
        prompts: PromptImprovementRepository,
        storage: StorageService,
        adapter: object,
        pricing: PricingService,
        environment_api_key: str | None,
        mock_failure_slots: set[int] | None = None,
    ) -> None:
        self.repository = repository
        self.candidates = candidates
        self.prompts = prompts
        self.storage = storage
        self.adapter = adapter
        self.pricing = pricing
        self.environment_api_key = environment_api_key
        self.mock_failure_slots = mock_failure_slots or set()

    def estimate(self, request: CandidateEstimateRequest) -> CandidateEstimate:
        run = self._require_run(request.runId)
        phase, phase_steps = self._decision_phase(run, request.newPhase)
        pricing = self.pricing.resolve(run.model, run.pricingVersion)
        if isinstance(self.adapter, MockImageAdapter):
            minimum = maximum = 0
            warning = "Mock estimate. No provider request will occur."
        else:
            minimum, maximum = self.pricing.output_range(pricing, run.size, run.quality)
            warning = (
                "Every candidate is a separate paid image request. Input token usage is not "
                "known before generation."
            )
        batch_minimum = minimum * request.candidateCount
        batch_maximum = maximum * request.candidateCount
        remaining_maximum = maximum * max(0, phase_steps - 1)
        budget_remaining = (
            max(0, run.estimatedBudgetMicroUsd - run.estimatedCostMicroUsd)
            if run.estimatedBudgetMicroUsd is not None
            else None
        )
        return CandidateEstimate(
            runId=run.id,
            candidateCount=request.candidateCount,
            perCandidateMinimumMicroUsd=minimum,
            perCandidateMinimumUsd=format_micro_usd(minimum) or "0.000000",
            perCandidateMaximumMicroUsd=maximum,
            perCandidateMaximumUsd=format_micro_usd(maximum) or "0.000000",
            batchMinimumMicroUsd=batch_minimum,
            batchMinimumUsd=format_micro_usd(batch_minimum) or "0.000000",
            batchMaximumMicroUsd=batch_maximum,
            batchMaximumUsd=format_micro_usd(batch_maximum) or "0.000000",
            remainingPhaseMaximumMicroUsd=remaining_maximum,
            remainingPhaseMaximumUsd=format_micro_usd(remaining_maximum) or "0.000000",
            projectedRunTotalMicroUsd=(
                run.estimatedCostMicroUsd + batch_maximum + remaining_maximum
            ),
            projectedRunTotalUsd=(
                format_micro_usd(run.estimatedCostMicroUsd + batch_maximum + remaining_maximum)
                or "0.000000"
            ),
            currentCostMicroUsd=run.estimatedCostMicroUsd,
            currentCostUsd=run.estimatedCostUsd,
            budgetRemainingMicroUsd=budget_remaining,
            budgetRemainingUsd=format_micro_usd(budget_remaining),
            pricingVersion=pricing.version,
            assumptions=[
                f"{request.candidateCount} independent one-image edit requests run sequentially.",
                "All candidates use the same source, prompt, and generation settings.",
                f"{max(0, phase_steps - 1)} remaining phase steps use normal single-result edits.",
            ],
            warning=warning,
        )

    def create(
        self,
        run_id: str,
        request: CreateCandidateBatchRequest,
        temporary_key: str | None,
    ) -> tuple[CandidateBatch, str]:
        run = self._require_run(run_id)
        if run.status in {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.AWAITING_SELECTION}:
            raise public_error("run_active", "This run already has active work.")
        if run.status is RunStatus.FAILED or any(
            step.status is StepStatus.FAILED for step in run.steps
        ):
            raise public_error("step_retry_required", "Retry the failed logical step first.")
        if self.candidates.active_for_run(run.id):
            raise public_error("candidate_batch_active", "This run already has a decision point.")
        source = self._latest_source(run)
        phase, _ = self._decision_phase(run, request.newPhase)
        if request.newPhase:
            self._validate_improvement(request.newPhase)
        api_key = self._api_key(temporary_key) if request.startImmediately else ""
        effective_budget = self._effective_budget(run, request)
        estimate = self.estimate(
            CandidateEstimateRequest(
                runId=run.id,
                candidateCount=request.candidateCount,
                newPhase=request.newPhase,
            )
        )
        if (
            effective_budget is not None
            and run.estimatedCostMicroUsd + estimate.batchMaximumMicroUsd > effective_budget
            and not isinstance(self.adapter, MockImageAdapter)
        ):
            raise public_error(
                "estimated_budget_exceeded",
                "The spending limit does not admit the full estimated candidate set.",
            )

        created_at = now_iso()
        batch_id = uuid.uuid4().hex
        step_id = uuid.uuid4().hex
        step_index = run.completedIterations + 1
        phase_values = None
        requested_iterations = run.requestedIterations
        if request.newPhase:
            phase_id = uuid.uuid4().hex
            phase_ordinal = len(run.phases) + 1
            requested_iterations = run.requestedIterations + request.newPhase.requestedSteps
            if requested_iterations > 50:
                raise public_error("operation_limit", "A run cannot exceed 50 sequence steps.")
            phase_values = self._phase_values(
                run,
                phase_id,
                phase_ordinal,
                request.newPhase,
                step_index,
                created_at,
            )
            phase_name = request.newPhase.name.strip()
            phase_prompt = request.newPhase.prompt.strip()
            phase_step_index = 1
        else:
            assert phase is not None
            phase_id = phase.id
            phase_ordinal = phase.ordinal
            phase_name = phase.name
            phase_prompt = phase.prompt
            phase_step_index = step_index - phase.startStepIndex + 1
        settings_json = json.dumps(run.settings.model_dump(mode="json"), separators=(",", ":"))
        step_values = self._step_values(
            run,
            step_id,
            batch_id,
            step_index,
            source.id,
            phase_id,
            phase_name,
            phase_ordinal,
            phase_step_index,
            phase_prompt,
            created_at,
        )
        batch_values = {
            "id": batch_id,
            "run_id": run.id,
            "phase_id": phase_id,
            "target_step_id": step_id,
            "target_step_index": step_index,
            "phase_step_index": phase_step_index,
            "source_artifact_id": source.id,
            "source_run_name_snapshot": run.name,
            "source_frame_label": (
                f"Step {run.completedIterations}" if run.completedIterations else "Source image"
            ),
            "source_width": source.width,
            "source_height": source.height,
            "source_media_type": source.mediaType,
            "lineage_id_snapshot": run.lineageId,
            "phase_name_snapshot": phase_name,
            "phase_ordinal_snapshot": phase_ordinal,
            "operation": GenerationOperation.EDIT.value,
            "prompt_snapshot": phase_prompt,
            "settings_json": settings_json,
            "settings_schema_version": CANDIDATE_SETTINGS_SCHEMA_VERSION,
            "model": run.model,
            "candidate_count": request.candidateCount,
            "status": CandidateBatchStatus.QUEUED.value,
            "selected_candidate_id": None,
            "completed_candidates": 0,
            "failed_candidates": 0,
            "estimated_cost_micro_usd": estimate.batchMaximumMicroUsd,
            "observed_cost_micro_usd": 0,
            "pricing_version": estimate.pricingVersion,
            "previous_run_status": run.status.value,
            "cancel_requested_at": None,
            "created_at": created_at,
            "started_at": None,
            "ready_at": None,
            "resolved_at": None,
            "completed_at": None,
            "error_code": None,
            "error_message": None,
        }
        candidate_values = [
            {
                "id": uuid.uuid4().hex,
                "batch_id": batch_id,
                "ordinal": ordinal,
                "status": CandidateStatus.QUEUED.value,
                "retry_count": 0,
                "pricing_version": estimate.pricingVersion,
                "cost_complete": 0,
                "created_at": created_at,
            }
            for ordinal in range(1, request.candidateCount + 1)
        ]
        run_updates: dict[str, object] = {
            "status": RunStatus.QUEUED.value,
            "completed_at": None,
            "stop_requested_at": None,
            "stop_reason": None,
            "stopped_at": None,
        }
        if request.newPhase:
            run_updates.update(
                {
                    "requested_iterations": requested_iterations,
                    "iteration_prompt": phase_prompt,
                    "prompt": phase_prompt,
                }
            )
        if request.removeBudget:
            run_updates["estimated_budget_micro_usd"] = None
        elif request.estimatedBudgetMicroUsd is not None:
            run_updates["estimated_budget_micro_usd"] = request.estimatedBudgetMicroUsd
        try:
            self.candidates.create_decision(
                run.id,
                phase_values,
                step_values,
                batch_values,
                candidate_values,
                run_updates,
            )
        except ValueError as error:
            if str(error) == "active_batch":
                raise public_error(
                    "candidate_batch_active", "This run already has a decision point."
                ) from error
            raise
        created = self.candidates.batch(batch_id)
        assert created is not None
        return created, api_key

    def execute(self, batch_id: str, api_key: str) -> None:
        batch = self._require_batch(batch_id)
        if batch.status is not CandidateBatchStatus.QUEUED:
            return
        started_at = now_iso()
        self.candidates.update_batch(
            batch_id,
            {"status": CandidateBatchStatus.RUNNING.value, "started_at": started_at},
        )
        self.repository.update("runs", batch.runId, {"status": RunStatus.RUNNING.value})
        self.repository.update(
            "steps",
            batch.targetStepId,
            {"status": StepStatus.RUNNING.value, "started_at": started_at},
        )
        self.repository.set_phase_status(batch.phaseId, PhaseStatus.ACTIVE, started_at=started_at)
        stopped_reason: str | None = None
        for candidate in self._require_batch(batch_id).candidates:
            if candidate.status is not CandidateStatus.QUEUED:
                continue
            current = self._require_batch(batch_id)
            if current.cancelRequestedAt:
                stopped_reason = "Candidate generation stopped after the current candidate."
                break
            run = self._require_run(current.runId)
            if not self._budget_admits_one(run):
                stopped_reason = "The spending limit stopped the remaining candidates."
                break
            self._execute_candidate(current, candidate.id, candidate.ordinal, api_key)
        if stopped_reason:
            self.candidates.cancel_unstarted(batch_id, stopped_reason)
        self._finalize(batch_id, stopped_reason)

    def cancel(self, batch_id: str) -> CandidateBatch:
        batch = self._require_batch(batch_id)
        if batch.status not in {CandidateBatchStatus.QUEUED, CandidateBatchStatus.RUNNING}:
            return batch
        self.candidates.request_cancel(batch_id)
        return self._require_batch(batch_id)

    def retry(self, batch_id: str, temporary_key: str | None) -> tuple[CandidateBatch, str]:
        self._require_batch(batch_id)
        api_key = self._api_key(temporary_key)
        reset = self.candidates.reset_for_retry(batch_id)
        if reset < 0:
            raise public_error(
                "candidate_batch_active", "This candidate set cannot be retried now."
            )
        if reset == 0:
            raise public_error("candidate_retry_empty", "This candidate set has no missing slots.")
        return self._require_batch(batch_id), api_key

    def select(
        self, batch_id: str, candidate_id: str, temporary_key: str | None
    ) -> tuple[SelectCandidateResponse, str | None]:
        batch = self._require_batch(batch_id)
        run = self._require_run(batch.runId)
        more_work = run.completedIterations + 1 < run.requestedIterations
        api_key = self._api_key(temporary_key) if more_work else None
        result = self.candidates.select(batch_id, candidate_id)
        if result is None:
            raise public_error("not_found", "The candidate set was not found.")
        selected_more_work, reason = result
        if reason != "selected":
            messages = {
                "resolved": "This candidate decision is already resolved.",
                "wrong_batch": "The selected candidate does not belong to this set.",
                "candidate_unavailable": "Only a completed candidate can be selected.",
                "step_conflict": "The decision point changed before selection completed.",
            }
            raise public_error("candidate_selection_invalid", messages[reason])
        updated = self._require_run(batch.runId)
        selected_batch = self._require_batch(batch_id)
        step = next(item for item in updated.steps if item.id == batch.targetStepId)
        return (
            SelectCandidateResponse(
                candidateBatch=selected_batch,
                step=step,
                run=updated,
                generationQueued=selected_more_work,
            ),
            api_key,
        )

    def frames(self, batch_id: str) -> list[FrameReference]:
        batch = self._require_batch(batch_id)
        run = self._require_run(batch.runId)
        frames: list[FrameReference] = []
        for candidate in batch.candidates:
            if not candidate.artifact:
                continue
            frames.append(
                FrameReference(
                    artifactId=candidate.artifact.id,
                    runId=run.id,
                    runName=run.name,
                    lineageId=run.lineageId,
                    stepIndex=batch.targetStepIndex,
                    label=f"Candidate {candidate_label(candidate.ordinal)}",
                    kind="candidate",
                    operation=GenerationOperation.EDIT,
                    promptSnapshot=batch.promptSnapshot,
                    originType=run.originType,
                    mediaType=candidate.artifact.mediaType,
                    phaseId=batch.phaseId,
                    phaseName=batch.phaseNameSnapshot,
                    phaseOrdinal=batch.phaseOrdinalSnapshot,
                    phaseStepIndex=batch.phaseStepIndex,
                    candidateBatchId=batch.id,
                    candidateId=candidate.id,
                    candidateOrdinal=candidate.ordinal,
                    candidateSelected=batch.selectedCandidateId == candidate.id,
                    candidateCommitted=(
                        batch.status is CandidateBatchStatus.RESOLVED
                        and batch.selectedCandidateId == candidate.id
                    ),
                    url=candidate.artifact.url,
                    width=candidate.artifact.width,
                    height=candidate.artifact.height,
                    createdAt=candidate.artifact.createdAt,
                )
            )
        return frames

    def _execute_candidate(
        self, batch: CandidateBatch, candidate_id: str, ordinal: int, api_key: str
    ) -> None:
        started_at = now_iso()
        self.candidates.update_candidate(
            candidate_id,
            {"status": CandidateStatus.RUNNING.value, "started_at": started_at},
        )
        started = time.monotonic()
        try:
            if isinstance(self.adapter, MockImageAdapter) and ordinal in self.mock_failure_slots:
                self._record_mock_failure(candidate_id)
                raise public_error("mock_candidate_failure", "Mock candidate slot failed.")
            stored = self.repository.artifact_path(batch.sourceArtifactId)
            if stored is None:
                raise public_error("storage_failure", "The candidate source is unavailable.")
            result = self._call_adapter(batch, candidate_id, ordinal, stored[1], api_key)
            media_type = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}[
                batch.settings.outputFormat
            ]
            image = self.storage.store_candidate(result.image_bytes, media_type)
            self.repository.insert(
                "artifacts",
                {
                    "id": image.artifact_id,
                    "run_id": batch.runId,
                    "step_id": batch.targetStepId,
                    "kind": "candidate",
                    "display_name": (
                        f"candidate-{candidate_label(ordinal)}-{batch.targetStepIndex}."
                        f"{batch.settings.outputFormat}"
                    ),
                    "media_type": image.media_type,
                    "size_bytes": image.size_bytes,
                    "width": image.width,
                    "height": image.height,
                    "storage_path": image.relative_path,
                    "created_at": now_iso(),
                },
            )
            latency = round((time.monotonic() - started) * 1000)
            cost, basis, complete = self._result_cost(batch, result)
            attempts = self._candidate_attempt_count(candidate_id)
            self.candidates.update_candidate(
                candidate_id,
                {
                    "status": CandidateStatus.COMPLETED.value,
                    "artifact_id": image.artifact_id,
                    "latency_ms": latency,
                    "retry_count": max(result.retry_count, attempts - 1),
                    "provider_request_id": result.provider_request_id,
                    "resolved_model": result.resolved_model,
                    "input_text_tokens": result.usage.inputTextTokens,
                    "cached_input_text_tokens": result.usage.cachedInputTextTokens,
                    "input_image_tokens": result.usage.inputImageTokens,
                    "cached_input_image_tokens": result.usage.cachedInputImageTokens,
                    "output_image_tokens": result.usage.outputImageTokens,
                    "total_tokens": result.usage.totalTokens,
                    "estimated_cost_micro_usd": cost,
                    "cost_basis": basis.value,
                    "cost_complete": int(complete),
                    "error_code": None,
                    "error_message": None,
                    "completed_at": now_iso(),
                },
            )
            run = self._require_run(batch.runId)
            self.repository.update(
                "runs",
                run.id,
                {
                    "estimated_cost_micro_usd": run.estimatedCostMicroUsd + (cost or 0),
                    "resolved_model": result.resolved_model or run.resolvedModel,
                },
            )
        except Exception as error:
            failure = (
                error
                if isinstance(error, AppError)
                else public_error("provider_service", "Candidate generation failed unexpectedly.")
            )
            self.candidates.update_candidate(
                candidate_id,
                {
                    "status": CandidateStatus.FAILED.value,
                    "latency_ms": round((time.monotonic() - started) * 1000),
                    "retry_count": max(0, self._candidate_attempt_count(candidate_id) - 1),
                    "error_code": failure.code,
                    "error_message": failure.safe_message,
                    "completed_at": now_iso(),
                },
            )

    def _call_adapter(
        self,
        batch: CandidateBatch,
        candidate_id: str,
        ordinal: int,
        source_path: str,
        api_key: str,
    ) -> GenerationResult:
        first_attempt = self.candidates.next_attempt_number(candidate_id)

        def record(event: AttemptEvent) -> None:
            number = first_attempt + event.attempt_number - 1
            existing = self.candidates.attempt_row(candidate_id, number)
            values = {
                "status": event.status.value,
                "completed_at": (
                    event.occurred_at if event.status is not AttemptStatus.RUNNING else None
                ),
                "latency_ms": event.latency_ms,
                "provider_request_id": event.provider_request_id,
                "provider_status_code": event.provider_status_code,
                "error_code": event.error_code,
                "error_message": event.error_message,
                "retry_delay_ms": event.retry_delay_ms,
                "retry_reason": event.retry_reason,
            }
            if existing is None:
                self.candidates.insert_attempt(
                    {
                        "id": uuid.uuid4().hex,
                        "candidate_id": candidate_id,
                        "attempt_number": number,
                        "started_at": event.occurred_at,
                        **values,
                    }
                )
            else:
                self.candidates.update_attempt(existing["id"], values)

        request = ImageGenerationRequest(
            operation=GenerationOperation.EDIT,
            prompt=batch.promptSnapshot,
            settings=batch.settings,
            source=self.storage.resolve(source_path),
            mock_variation_seed=(
                f"{batch.sourceArtifactId}:{batch.promptSnapshot}:{ordinal}"
                if isinstance(self.adapter, MockImageAdapter)
                else None
            ),
        )
        return self.adapter.generate(request, api_key, on_attempt=record)  # type: ignore[attr-defined]

    def _record_mock_failure(self, candidate_id: str) -> None:
        occurred_at = now_iso()
        self.candidates.insert_attempt(
            {
                "id": uuid.uuid4().hex,
                "candidate_id": candidate_id,
                "attempt_number": self.candidates.next_attempt_number(candidate_id),
                "status": AttemptStatus.FAILED.value,
                "started_at": occurred_at,
                "completed_at": occurred_at,
                "latency_ms": 0,
                "error_code": "mock_candidate_failure",
                "error_message": "Mock candidate slot failed.",
            }
        )

    def _finalize(self, batch_id: str, warning: str | None) -> None:
        completed, failed, _ = self.candidates.refresh_counts(batch_id)
        batch = self._require_batch(batch_id)
        finished_at = now_iso()
        if completed:
            if failed and warning is None:
                warning = (
                    f"{failed} candidate request failed. Completed candidates remain "
                    "available for selection or the missing slots can be retried."
                )
            self.candidates.update_batch(
                batch_id,
                {
                    "status": CandidateBatchStatus.AWAITING_SELECTION.value,
                    "ready_at": finished_at,
                    "completed_at": finished_at,
                    "error_code": "partial_candidate_set" if warning else None,
                    "error_message": warning,
                },
            )
            self.repository.update(
                "steps",
                batch.targetStepId,
                {"status": StepStatus.AWAITING_SELECTION.value, "completed_at": None},
            )
            self.repository.update(
                "runs",
                batch.runId,
                {"status": RunStatus.AWAITING_SELECTION.value, "completed_at": None},
            )
        elif batch.cancelRequestedAt:
            self.candidates.update_batch(
                batch_id,
                {
                    "status": CandidateBatchStatus.CANCELED.value,
                    "completed_at": finished_at,
                    "error_code": "candidate_canceled",
                    "error_message": warning or "Candidate generation was canceled.",
                },
            )
            self.repository.update(
                "steps",
                batch.targetStepId,
                {
                    "status": StepStatus.CANCELED.value,
                    "error_code": "candidate_canceled",
                    "error_message": "Candidate generation was canceled.",
                    "completed_at": finished_at,
                },
            )
            self.repository.update(
                "runs",
                batch.runId,
                {
                    "status": RunStatus.CANCELED.value,
                    "completed_at": finished_at,
                    "stop_reason": "candidateCanceled",
                    "stopped_at": finished_at,
                },
            )
            self.repository.set_phase_status(batch.phaseId, PhaseStatus.PAUSED)
        else:
            self.candidates.update_batch(
                batch_id,
                {
                    "status": CandidateBatchStatus.FAILED.value,
                    "completed_at": finished_at,
                    "error_code": "candidate_set_failed",
                    "error_message": warning or "No candidate completed successfully.",
                },
            )
            self.repository.update(
                "steps",
                batch.targetStepId,
                {
                    "status": StepStatus.FAILED.value,
                    "error_code": "candidate_set_failed",
                    "error_message": "No candidate completed successfully.",
                    "completed_at": finished_at,
                },
            )
            self.repository.update(
                "runs",
                batch.runId,
                {"status": RunStatus.FAILED.value, "completed_at": finished_at},
            )
            self.repository.set_phase_status(batch.phaseId, PhaseStatus.FAILED)

    def _decision_phase(
        self, run: Run, new_phase: CandidateNewPhaseRequest | None
    ) -> tuple[object | None, int]:
        remaining = next(
            (
                phase
                for phase in run.phases
                if phase.completedSteps < phase.requestedSteps
                and phase.status is not PhaseStatus.FAILED
            ),
            None,
        )
        if remaining:
            if new_phase is not None:
                raise public_error(
                    "candidate_phase_conflict",
                    "The unfinished phase must supply the next decision point.",
                )
            return remaining, remaining.requestedSteps - remaining.completedSteps
        if new_phase is None:
            raise public_error(
                "candidate_phase_required", "Add a phase for this candidate decision."
            )
        return None, new_phase.requestedSteps

    def _latest_source(self, run: Run):
        completed_ids = [
            step.outputArtifactId
            for step in run.steps
            if step.status is StepStatus.COMPLETED and step.outputArtifactId
        ]
        artifact_id = completed_ids[-1] if completed_ids else run.sourceArtifactId
        if artifact_id is None:
            if run.originType is RunOriginType.TEXT_PROMPT:
                raise public_error(
                    "candidate_source_unavailable",
                    "Generate the first prompt-origin frame before creating candidates.",
                )
            raise public_error(
                "candidate_source_unavailable", "No valid source frame is available."
            )
        artifact = next((item for item in run.artifacts if item.id == artifact_id), None)
        if artifact is None or self.repository.artifact_path(artifact.id) is None:
            raise public_error("storage_failure", "The candidate source frame is unavailable.")
        return artifact

    def _result_cost(
        self, batch: CandidateBatch, result: GenerationResult
    ) -> tuple[int | None, CostBasis, bool]:
        if isinstance(self.adapter, MockImageAdapter):
            return 0, CostBasis.MOCK, True
        pricing = self.pricing.resolve(batch.model, batch.pricingVersion)
        usage_cost = self.pricing.usage_cost(pricing, result.usage)
        if usage_cost is not None:
            return usage_cost, CostBasis.PROVIDER_USAGE, True
        _, maximum = self.pricing.output_range(pricing, batch.settings.size, batch.settings.quality)
        return maximum, CostBasis.CATALOG_ESTIMATE, False

    def _budget_admits_one(self, run: Run) -> bool:
        if run.estimatedBudgetMicroUsd is None or isinstance(self.adapter, MockImageAdapter):
            return True
        pricing = self.pricing.resolve(run.model, run.pricingVersion)
        _, maximum = self.pricing.output_range(pricing, run.size, run.quality)
        return run.estimatedCostMicroUsd + maximum <= run.estimatedBudgetMicroUsd

    @staticmethod
    def _effective_budget(run: Run, request: CreateCandidateBatchRequest) -> int | None:
        if request.removeBudget:
            return None
        return (
            request.estimatedBudgetMicroUsd
            if request.estimatedBudgetMicroUsd is not None
            else run.estimatedBudgetMicroUsd
        )

    def _validate_improvement(self, phase: CandidateNewPhaseRequest) -> None:
        if not phase.promptImprovementId:
            return
        improvement = self.prompts.get(phase.promptImprovementId)
        if (
            improvement is None
            or improvement.purpose is not PromptPurpose.ITERATION_EDIT
            or improvement.acceptedPrompt != phase.prompt.strip()
        ):
            raise public_error(
                "prompt_improvement_invalid",
                "The accepted prompt improvement does not match this phase prompt.",
            )

    def _api_key(self, temporary_key: str | None) -> str:
        api_key = temporary_key or self.environment_api_key
        if not api_key and not isinstance(self.adapter, MockImageAdapter):
            raise public_error(
                "missing_api_key", "Configure OPENAI_API_KEY or enter a temporary key."
            )
        return api_key or "mock"

    def _candidate_attempt_count(self, candidate_id: str) -> int:
        row = self.candidates.db.query_one(
            "SELECT COUNT(*) AS value FROM candidate_attempts WHERE candidate_id = ?",
            (candidate_id,),
        )
        return int(row["value"] if row else 0)

    @staticmethod
    def _phase_values(
        run: Run,
        phase_id: str,
        ordinal: int,
        phase: CandidateNewPhaseRequest,
        start: int,
        created_at: str,
    ) -> dict[str, object]:
        return {
            "id": phase_id,
            "run_id": run.id,
            "ordinal": ordinal,
            "name": phase.name.strip(),
            "prompt": phase.prompt.strip(),
            "requested_steps": phase.requestedSteps,
            "start_step_index": start,
            "end_step_index": start + phase.requestedSteps - 1,
            "completed_steps": 0,
            "status": PhaseStatus.PLANNED.value,
            "revision": 1,
            "prompt_improvement_id": phase.promptImprovementId,
            "created_at": created_at,
        }

    @staticmethod
    def _step_values(
        run: Run,
        step_id: str,
        batch_id: str,
        index: int,
        source_id: str,
        phase_id: str,
        phase_name: str,
        phase_ordinal: int,
        phase_step_index: int,
        prompt: str,
        created_at: str,
    ) -> dict[str, object]:
        return {
            "id": step_id,
            "run_id": run.id,
            "step_index": index,
            "status": StepStatus.QUEUED.value,
            "input_artifact_id": source_id,
            "operation": GenerationOperation.EDIT.value,
            "execution_mode": StepExecutionMode.CANDIDATE_SET.value,
            "candidate_batch_id": batch_id,
            "model": run.model,
            "resolved_model": run.resolvedModel,
            "size": run.size,
            "quality": run.quality,
            "output_format": run.outputFormat,
            "prompt_snapshot": prompt,
            "phase_id": phase_id,
            "phase_step_index": phase_step_index,
            "phase_name_snapshot": phase_name,
            "phase_ordinal_snapshot": phase_ordinal,
            "size_mode": run.settings.sizeMode.value,
            "width": run.settings.width,
            "height": run.settings.height,
            "output_compression": run.settings.outputCompression,
            "background": run.settings.background,
            "moderation": run.settings.moderation,
            "retry_count": 0,
            "pricing_version": run.pricingVersion,
            "cost_complete": 0,
            "created_at": created_at,
        }

    def _require_run(self, run_id: str) -> Run:
        run = self.repository.get(run_id)
        if run is None:
            raise public_error("not_found", "The requested run was not found.")
        return run

    def _require_batch(self, batch_id: str) -> CandidateBatch:
        batch = self.candidates.batch(batch_id)
        if batch is None:
            raise public_error("not_found", "The requested candidate set was not found.")
        return batch


def candidate_label(ordinal: int) -> str:
    return chr(ord("A") + ordinal - 1)
