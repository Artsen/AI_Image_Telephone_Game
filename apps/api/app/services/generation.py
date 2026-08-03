from __future__ import annotations

import time
import uuid
from pathlib import Path

from app.domain.models import (
    AttemptStatus,
    CostBasis,
    CreateRunPhaseRequest,
    DeleteRunResponse,
    GenerationOperation,
    ImageGenerationSettings,
    PhaseStatus,
    RetryStepResponse,
    Run,
    RunOriginType,
    RunPhase,
    RunStatus,
    StepStatus,
    StopRunResponse,
    now_iso,
)
from app.domain.state import can_transition_run
from app.repositories.runs import RunRepository

from .capabilities import legacy_settings, normalize_settings
from .errors import AppError, public_error
from .openai_adapter import (
    AttemptEvent,
    GenerationResult,
    ImageGenerationRequest,
    MockImageAdapter,
    OpenAIImageAdapter,
)
from .phases import phase_values
from .pricing import PricingService
from .storage import StorageService, StoredImage


class GenerationService:
    def __init__(
        self,
        repository: RunRepository,
        storage: StorageService,
        adapter: OpenAIImageAdapter,
        environment_api_key: str | None,
        pricing: PricingService | None = None,
    ) -> None:
        self.repository = repository
        self.storage = storage
        self.adapter = adapter
        self.environment_api_key = environment_api_key
        self.pricing = pricing or PricingService()

    def create_draft(
        self,
        upload: object,
        filename: str,
        media_type: str,
        name: str,
        prompt: str,
        model: str,
        iterations: int,
        size: str = "auto",
        quality: str = "medium",
        output_format: str = "png",
        estimated_budget_micro_usd: int | None = None,
        settings: ImageGenerationSettings | None = None,
        phases: list[CreateRunPhaseRequest] | None = None,
    ) -> Run:
        if not 1 <= iterations <= 50:
            raise public_error("validation_error", "Choose between 1 and 50 iterations.")
        if not prompt.strip():
            raise public_error("validation_error", "A replication prompt is required.")
        normalized = (
            normalize_settings(settings)
            if settings
            else legacy_settings(model, size, quality, output_format)
        )
        pricing = self.pricing.resolve(normalized.model)
        source = self.storage.store_upload(upload, media_type)
        run_id = uuid.uuid4().hex
        lineage_id = f"lin_{run_id[:24]}"
        created_at = now_iso()
        planned = phases or [
            CreateRunPhaseRequest(name="Phase 1", prompt=prompt, requestedSteps=iterations)
        ]
        if not planned:
            raise public_error("validation_error", "Add at least one phase to an image run.")
        total_steps = sum(item.requestedSteps for item in planned)
        if total_steps > 50:
            raise public_error("operation_limit", "A run cannot exceed 50 provider operations.")
        latest_prompt = planned[-1].prompt.strip()
        run_values = {
            "id": run_id,
            "name": name.strip() or "Untitled run",
            "status": RunStatus.DRAFT.value,
            "source_file_name": filename,
            "source_artifact_id": source.artifact_id,
            "origin_type": RunOriginType.UPLOADED_IMAGE.value,
            "lineage_id": lineage_id,
            "parent_run_id": None,
            "branch_source_artifact_id": None,
            "branch_source_run_id_snapshot": None,
            "branch_source_run_name_snapshot": None,
            "branch_source_step_index": None,
            "branch_source_frame_label": None,
            "branched_at": None,
            "prompt": latest_prompt,
            "initial_prompt": None,
            "iteration_prompt": latest_prompt,
            "model": normalized.model,
            "resolved_model": None,
            "size": normalized.size,
            "quality": normalized.quality,
            "output_format": normalized.outputFormat,
            "size_mode": normalized.sizeMode.value,
            "width": normalized.width,
            "height": normalized.height,
            "output_compression": normalized.outputCompression,
            "background": normalized.background,
            "moderation": normalized.moderation,
            "pricing_version": pricing.version,
            "requested_iterations": total_steps,
            "completed_iterations": 0,
            "created_at": created_at,
            "started_at": None,
            "completed_at": None,
            "total_latency_ms": 0,
            "estimated_cost_micro_usd": 0,
            "estimated_budget_micro_usd": estimated_budget_micro_usd,
            "stop_requested_at": None,
            "stop_reason": None,
            "stopped_at": None,
        }
        self.repository.insert_run_with_phases(
            run_values, phase_values(run_id, planned, 1, created_at)
        )
        self._insert_artifact(run_id, None, source, "source", filename)
        return self._require_run(run_id)

    def create_prompt_draft(
        self,
        name: str,
        initial_prompt: str,
        iteration_prompt: str,
        iterations: int,
        settings: ImageGenerationSettings,
        estimated_budget_micro_usd: int | None = None,
        phases: list[CreateRunPhaseRequest] | None = None,
        initial_prompt_improvement_id: str | None = None,
    ) -> Run:
        if not 1 <= iterations <= 50:
            raise public_error("validation_error", "Choose between 1 and 50 iterations.")
        if not initial_prompt.strip():
            raise public_error("validation_error", "An initial image prompt is required.")
        if phases is None and iterations > 1 and not iteration_prompt.strip():
            raise public_error("validation_error", "An iteration prompt is required.")
        normalized = normalize_settings(settings)
        pricing = self.pricing.resolve(normalized.model)
        run_id = uuid.uuid4().hex
        created_at = now_iso()
        planned = phases
        if planned is None:
            planned = (
                [
                    CreateRunPhaseRequest(
                        name="Phase 1",
                        prompt=iteration_prompt,
                        requestedSteps=iterations - 1,
                    )
                ]
                if iterations > 1
                else []
            )
        edit_steps = sum(item.requestedSteps for item in planned)
        if edit_steps > 49:
            raise public_error("operation_limit", "Prompt-origin runs allow 49 evolution steps.")
        latest_prompt = planned[-1].prompt.strip() if planned else iteration_prompt.strip()
        run_values = {
            "id": run_id,
            "name": name.strip() or "Untitled prompt run",
            "status": RunStatus.DRAFT.value,
            "source_file_name": None,
            "source_artifact_id": None,
            "origin_type": RunOriginType.TEXT_PROMPT.value,
            "lineage_id": f"lin_{run_id[:24]}",
            "parent_run_id": None,
            "branch_source_artifact_id": None,
            "branch_source_run_id_snapshot": None,
            "branch_source_run_name_snapshot": None,
            "branch_source_step_index": None,
            "branch_source_frame_label": None,
            "branched_at": None,
            "prompt": latest_prompt,
            "initial_prompt": initial_prompt.strip(),
            "iteration_prompt": latest_prompt,
            "initial_prompt_improvement_id": initial_prompt_improvement_id,
            "model": normalized.model,
            "resolved_model": None,
            "size": normalized.size,
            "quality": normalized.quality,
            "output_format": normalized.outputFormat,
            "size_mode": normalized.sizeMode.value,
            "width": normalized.width,
            "height": normalized.height,
            "output_compression": normalized.outputCompression,
            "background": normalized.background,
            "moderation": normalized.moderation,
            "pricing_version": pricing.version,
            "requested_iterations": 1 + edit_steps,
            "completed_iterations": 0,
            "created_at": created_at,
            "started_at": None,
            "completed_at": None,
            "total_latency_ms": 0,
            "estimated_cost_micro_usd": 0,
            "estimated_budget_micro_usd": estimated_budget_micro_usd,
            "stop_requested_at": None,
            "stop_reason": None,
            "stopped_at": None,
        }
        self.repository.insert_run_with_phases(
            run_values, phase_values(run_id, planned, 2, created_at)
        )
        return self._require_run(run_id)

    def queue_start(self, run_id: str, temporary_key: str | None) -> tuple[Run, str]:
        api_key = self._api_key(temporary_key)
        run = self._require_run(run_id)
        self._transition_run(
            run,
            RunStatus.QUEUED,
            {
                "completed_at": None,
                "stop_requested_at": None,
                "stop_reason": None,
                "stopped_at": None,
            },
        )
        return self._require_run(run_id), api_key

    def queue_continuation(
        self,
        run_id: str,
        additional_iterations: int,
        temporary_key: str | None,
        estimated_budget_micro_usd: int | None = None,
        remove_budget: bool = False,
    ) -> tuple[Run, str]:
        if not 1 <= additional_iterations <= 50:
            raise public_error("validation_error", "Add between 1 and 50 iterations.")
        api_key = self._api_key(temporary_key)
        run = self._require_run(run_id)
        if run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
            raise public_error("run_active", "This run is already processing.")
        if run.status not in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELED}:
            raise public_error("invalid_transition", "This run cannot be continued yet.")
        budget = (
            None
            if remove_budget
            else (
                estimated_budget_micro_usd
                if estimated_budget_micro_usd is not None
                else run.estimatedBudgetMicroUsd
            )
        )
        if budget is not None and budget < run.estimatedCostMicroUsd:
            raise public_error(
                "budget_below_spend",
                "The estimated spending limit cannot be below the accumulated estimated cost.",
            )
        failed = next(
            (
                step
                for step in run.steps
                if step.index == run.completedIterations + 1 and step.status is StepStatus.FAILED
            ),
            None,
        )
        unfinished = next(
            (phase for phase in run.phases if phase.completedSteps < phase.requestedSteps), None
        )
        try:
            self.repository.append_phase(
                run.id,
                "Continuation",
                run.iterationPrompt,
                additional_iterations,
                budget=budget,
            )
        except ValueError as error:
            raise public_error(
                "operation_limit", "A run cannot exceed 50 provider operations."
            ) from error
        run = self._require_run(run_id)
        values = {
            "requested_iterations": run.requestedIterations,
            "completed_at": None,
            "estimated_budget_micro_usd": budget,
            "stop_requested_at": None,
            "stop_reason": None,
            "stopped_at": None,
        }
        if failed:
            self.repository.update(
                "steps",
                failed.id,
                {
                    "status": StepStatus.QUEUED.value,
                    "latency_ms": None,
                    "error_code": None,
                    "error_message": None,
                    "started_at": None,
                    "completed_at": None,
                },
            )
            if failed.phaseId:
                self.repository.set_phase_status(failed.phaseId, PhaseStatus.ACTIVE)
        elif unfinished:
            self.repository.set_phase_status(unfinished.id, PhaseStatus.ACTIVE)
        self._transition_run(run, RunStatus.QUEUED, values)
        return self._require_run(run_id), api_key

    def stop(self, run_id: str) -> StopRunResponse:
        run = self._require_run(run_id)
        requested_at = run.stopRequestedAt or now_iso()
        status = self.repository.request_stop(run_id, requested_at, "userRequested")
        if status is None:
            raise public_error("not_found", "The requested run was not found.")
        current = self._require_run(run_id)
        if current.status not in {RunStatus.RUNNING, RunStatus.CANCELED}:
            raise public_error("invalid_transition", "Only queued or running runs can be stopped.")
        return StopRunResponse(
            runId=run_id,
            status=current.status,
            stopRequestedAt=current.stopRequestedAt,
            stopReason="userRequested",
            message=(
                "Queued run canceled before generation started."
                if current.status is RunStatus.CANCELED
                else "Stopping after the current image finishes. No additional steps will start."
            ),
        )

    def queue_retry(
        self, run_id: str, step_index: int, temporary_key: str | None
    ) -> tuple[RetryStepResponse, str]:
        api_key = self._api_key(temporary_key)
        result = self.repository.reset_failed_step(run_id, step_index)
        if result is None:
            raise public_error("not_found", "The failed logical iteration was not found.")
        if result == -1:
            raise public_error("run_active", "This run is already processing.")
        if result == -2:
            raise public_error(
                "step_not_retryable", "Only a failed logical iteration can be retried."
            )
        return RetryStepResponse(
            runId=run_id,
            stepIndex=step_index,
            status=RunStatus.QUEUED,
            attemptNumber=result,
        ), api_key

    def execute(self, run_id: str, api_key: str) -> None:
        if not self.repository.transition(
            "runs",
            run_id,
            {RunStatus.QUEUED.value},
            RunStatus.RUNNING.value,
            {"started_at": self._require_run(run_id).startedAt or now_iso()},
        ):
            return
        while True:
            run = self._require_run(run_id)
            if run.stopRequestedAt:
                self._cancel_running(run, run.stopReason or "userRequested")
                return
            if run.completedIterations >= run.requestedIterations:
                self.repository.transition(
                    "runs",
                    run_id,
                    {RunStatus.RUNNING.value},
                    RunStatus.COMPLETED.value,
                    {"completed_at": now_iso()},
                )
                return
            if not self._budget_admits(run):
                self._cancel_running(run, "estimatedBudgetReached")
                return
            try:
                self._execute_step(run, api_key)
            except AppError:
                self._fail_run(run.id)
                return
            current = self._require_run(run_id)
            if current.status is RunStatus.FAILED:
                return
            if current.stopRequestedAt:
                self._cancel_running(current, current.stopReason or "userRequested")
                return

    def delete(self, run_id: str) -> DeleteRunResponse:
        run = self._require_run(run_id)
        if run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
            raise public_error("run_active", "Stop the active run before deleting it.")
        if self.repository.active_exports_reference_run(run_id):
            raise public_error(
                "export_active",
                "Active exports must finish or be canceled before this run can be deleted. "
                "Completed exports will remain available.",
            )
        paths = self.repository.artifact_paths_for_run(run_id)
        staged = self.storage.stage_run_deletion(run_id, paths)
        try:
            if not self.repository.delete(run_id):
                raise public_error("not_found", "The requested run was not found.")
        except Exception:
            self.storage.restore_staged(staged)
            raise
        cleanup_complete = self.storage.finalize_staged(run_id)
        return DeleteRunResponse(
            runId=run_id,
            deleted=True,
            deletedFiles=len(staged),
            cleanupPending=not cleanup_complete,
        )

    def _execute_step(self, run: Run, api_key: str) -> None:
        step_index = run.completedIterations + 1
        existing = self.repository.step_row(run.id, step_index)
        if existing is not None and existing["status"] != StepStatus.QUEUED.value:
            raise public_error("step_conflict", "The next logical iteration is not ready.")
        input_artifact = (
            next(
                (item for item in run.artifacts if item.id == existing["input_artifact_id"]),
                None,
            )
            if existing is not None
            else self._latest_successful_artifact(run)
        )
        operation = (
            GenerationOperation.GENERATE
            if step_index == 1 and run.originType is RunOriginType.TEXT_PROMPT
            else GenerationOperation.EDIT
        )
        phase = None
        if operation is GenerationOperation.EDIT:
            phase = self.repository.phase_for_step(run.id, step_index)
            if phase is None:
                raise public_error("phase_missing", "The next edit step has no valid prompt phase.")
            if phase.status is PhaseStatus.PLANNED:
                self.repository.set_phase_status(phase.id, PhaseStatus.ACTIVE, started_at=now_iso())
                phase = self.repository.phase(run.id, phase.id)
        if operation is GenerationOperation.EDIT and input_artifact is None:
            raise public_error("storage_failure", "The saved logical input is unavailable.")
        stored = self.repository.artifact_path(input_artifact.id) if input_artifact else None
        if operation is GenerationOperation.EDIT and stored is None:
            raise public_error("storage_failure", "The continuation input is unavailable.")
        step_id = existing["id"] if existing is not None else uuid.uuid4().hex
        if existing is None:
            self._create_step(
                run,
                step_id,
                step_index,
                input_artifact.id if input_artifact else None,
                operation,
                phase,
            )
        current = self._require_run(run.id)
        if current.stopRequestedAt or not self._budget_admits(current):
            return
        started_at = now_iso()
        if not self.repository.transition(
            "steps",
            step_id,
            {StepStatus.QUEUED.value},
            StepStatus.RUNNING.value,
            {"started_at": started_at},
        ):
            raise public_error("step_conflict", "The logical iteration state changed.")
        current = self._require_run(run.id)
        if current.stopRequestedAt:
            self.repository.transition(
                "steps",
                step_id,
                {StepStatus.RUNNING.value},
                StepStatus.CANCELED.value,
                {"completed_at": now_iso()},
            )
            return
        started = time.monotonic()
        try:
            step_row = self.repository.step_row(run.id, step_index)
            if step_row is None:
                raise public_error("step_conflict", "The logical iteration is unavailable.")
            result = self._call_adapter(step_row, stored[1] if stored else None, api_key)
            media_type = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}[
                step_row["output_format"]
            ]
            generated = self.storage.store_generated(result.image_bytes, media_type)
            latency = round((time.monotonic() - started) * 1000)
            completed_at = now_iso()
            self._insert_artifact(
                run.id,
                step_id,
                generated,
                "generated",
                (
                    f"{Path(run.sourceFileName or run.name).stem}-step-{step_index}."
                    f"{step_row['output_format']}"
                ),
            )
            cost, basis, complete = self._result_cost(run, result)
            self.repository.transition(
                "steps",
                step_id,
                {StepStatus.RUNNING.value},
                StepStatus.COMPLETED.value,
                {
                    "output_artifact_id": generated.artifact_id,
                    "latency_ms": latency,
                    "retry_count": max(
                        result.retry_count,
                        len(self._require_run(run.id).steps[-1].attempts) - 1,
                    ),
                    "resolved_model": result.resolved_model,
                    "provider_request_id": result.provider_request_id,
                    "input_text_tokens": result.usage.inputTextTokens,
                    "cached_input_text_tokens": result.usage.cachedInputTextTokens,
                    "input_image_tokens": result.usage.inputImageTokens,
                    "cached_input_image_tokens": result.usage.cachedInputImageTokens,
                    "output_image_tokens": result.usage.outputImageTokens,
                    "total_tokens": result.usage.totalTokens,
                    "estimated_cost_micro_usd": cost,
                    "cost_basis": basis.value,
                    "pricing_version": run.pricingVersion,
                    "cost_complete": int(complete),
                    "completed_at": completed_at,
                },
            )
            current = self._require_run(run.id)
            self.repository.update(
                "runs",
                run.id,
                {
                    "completed_iterations": current.completedIterations + 1,
                    "total_latency_ms": (current.totalLatencyMs or 0) + latency,
                    "estimated_cost_micro_usd": current.estimatedCostMicroUsd + (cost or 0),
                    "resolved_model": result.resolved_model or current.resolvedModel,
                },
            )
            if step_row["phase_id"]:
                self.repository.complete_phase_step(step_row["phase_id"])
        except Exception as error:
            failure = (
                error
                if isinstance(error, AppError)
                else public_error("provider_service", "The image provider failed unexpectedly.")
            )
            latency = round((time.monotonic() - started) * 1000)
            completed_at = now_iso()
            attempts = self._require_run(run.id).steps[-1].attempts
            self.repository.transition(
                "steps",
                step_id,
                {StepStatus.RUNNING.value},
                StepStatus.FAILED.value,
                {
                    "latency_ms": latency,
                    "retry_count": max(0, len(attempts) - 1),
                    "provider_request_id": attempts[-1].providerRequestId if attempts else None,
                    "error_code": failure.code,
                    "error_message": failure.safe_message,
                    "completed_at": completed_at,
                },
            )
            if (step_row := self.repository.step_row(run.id, step_index)) and step_row["phase_id"]:
                self.repository.set_phase_status(step_row["phase_id"], PhaseStatus.FAILED)
            current = self._require_run(run.id)
            self.repository.transition(
                "runs",
                run.id,
                {RunStatus.RUNNING.value},
                RunStatus.FAILED.value,
                {
                    "completed_at": completed_at,
                    "total_latency_ms": (current.totalLatencyMs or 0) + latency,
                },
            )

    def _call_adapter(self, step_row, relative_path: str | None, api_key: str) -> GenerationResult:
        step_id = step_row["id"]
        first_attempt = self.repository.next_attempt_number(step_id)

        def record(event: AttemptEvent) -> None:
            number = first_attempt + event.attempt_number - 1
            existing = self.repository.attempt_row(step_id, number)
            values = {
                "status": event.status.value,
                "completed_at": event.occurred_at
                if event.status is not AttemptStatus.RUNNING
                else None,
                "latency_ms": event.latency_ms,
                "provider_request_id": event.provider_request_id,
                "provider_status_code": event.provider_status_code,
                "error_code": event.error_code,
                "error_message": event.error_message,
                "retry_delay_ms": event.retry_delay_ms,
                "retry_reason": event.retry_reason,
            }
            if existing is None:
                self.repository.insert(
                    "generation_attempts",
                    {
                        "id": uuid.uuid4().hex,
                        "step_id": step_id,
                        "attempt_number": number,
                        "started_at": event.occurred_at,
                        **values,
                    },
                )
            else:
                self.repository.update("generation_attempts", existing["id"], values)

        settings = ImageGenerationSettings(
            model=step_row["model"],
            quality=step_row["quality"],
            sizeMode=step_row["size_mode"],
            size=step_row["size"],
            width=step_row["width"],
            height=step_row["height"],
            outputFormat=step_row["output_format"],
            outputCompression=step_row["output_compression"],
            background=step_row["background"],
            moderation=step_row["moderation"],
        )
        request = ImageGenerationRequest(
            GenerationOperation(step_row["operation"]),
            step_row["prompt_snapshot"],
            settings,
            self.storage.resolve(relative_path) if relative_path else None,
        )
        if hasattr(self.adapter, "generate"):
            return self.adapter.generate(request, api_key, on_attempt=record)
        if request.operation is GenerationOperation.GENERATE:
            raise public_error(
                "provider_service", "The configured provider cannot generate prompt roots."
            )
        record(AttemptEvent(1, AttemptStatus.RUNNING, now_iso()))
        started = time.monotonic()
        try:
            result = self.adapter.edit(
                request.source,
                step_row["prompt_snapshot"],
                step_row["model"],
                api_key,
            )
            record(
                AttemptEvent(
                    1,
                    AttemptStatus.SUCCEEDED,
                    now_iso(),
                    latency_ms=round((time.monotonic() - started) * 1000),
                )
            )
            return result
        except Exception:
            record(
                AttemptEvent(
                    1,
                    AttemptStatus.FAILED,
                    now_iso(),
                    latency_ms=round((time.monotonic() - started) * 1000),
                )
            )
            raise

    def _create_step(
        self,
        run: Run,
        step_id: str,
        index: int,
        input_artifact_id: str | None,
        operation: GenerationOperation,
        phase: RunPhase | None,
    ) -> None:
        self.repository.insert(
            "steps",
            {
                "id": step_id,
                "run_id": run.id,
                "step_index": index,
                "status": StepStatus.QUEUED.value,
                "input_artifact_id": input_artifact_id,
                "output_artifact_id": None,
                "operation": operation.value,
                "model": run.model,
                "resolved_model": run.resolvedModel,
                "size": run.size,
                "quality": run.quality,
                "output_format": run.outputFormat,
                "prompt_snapshot": (
                    run.initialPrompt if operation is GenerationOperation.GENERATE else phase.prompt
                ),
                "phase_id": phase.id if phase else None,
                "phase_step_index": index - phase.startStepIndex + 1 if phase else None,
                "phase_name_snapshot": phase.name if phase else None,
                "phase_ordinal_snapshot": phase.ordinal if phase else None,
                "size_mode": run.settings.sizeMode.value,
                "width": run.settings.width,
                "height": run.settings.height,
                "output_compression": run.settings.outputCompression,
                "background": run.settings.background,
                "moderation": run.settings.moderation,
                "latency_ms": None,
                "retry_count": 0,
                "error_code": None,
                "error_message": None,
                "provider_request_id": None,
                "input_text_tokens": None,
                "cached_input_text_tokens": None,
                "input_image_tokens": None,
                "cached_input_image_tokens": None,
                "output_image_tokens": None,
                "total_tokens": None,
                "estimated_cost_micro_usd": None,
                "cost_basis": None,
                "pricing_version": run.pricingVersion,
                "cost_complete": 0,
                "created_at": now_iso(),
                "started_at": None,
                "completed_at": None,
            },
        )

    def _result_cost(
        self, run: Run, result: GenerationResult
    ) -> tuple[int | None, CostBasis, bool]:
        if isinstance(self.adapter, MockImageAdapter):
            return 0, CostBasis.MOCK, True
        pricing = self.pricing.resolve(run.model, run.pricingVersion)
        usage_cost = self.pricing.usage_cost(pricing, result.usage)
        if usage_cost is not None:
            return usage_cost, CostBasis.PROVIDER_USAGE, True
        minimum, maximum = self.pricing.output_range(pricing, run.size, run.quality)
        return maximum, CostBasis.CATALOG_ESTIMATE, False

    def _budget_admits(self, run: Run) -> bool:
        if run.estimatedBudgetMicroUsd is None or isinstance(self.adapter, MockImageAdapter):
            return True
        pricing = self.pricing.resolve(run.model, run.pricingVersion)
        _, maximum = self.pricing.output_range(pricing, run.size, run.quality)
        return run.estimatedCostMicroUsd + maximum <= run.estimatedBudgetMicroUsd

    def _cancel_running(self, run: Run, reason: str) -> None:
        stopped_at = now_iso()
        self.repository.transition(
            "runs",
            run.id,
            {RunStatus.RUNNING.value},
            RunStatus.CANCELED.value,
            {
                "stop_requested_at": run.stopRequestedAt or stopped_at,
                "stop_reason": reason,
                "stopped_at": stopped_at,
                "completed_at": stopped_at,
            },
        )
        active = next((phase for phase in run.phases if phase.status is PhaseStatus.ACTIVE), None)
        if active:
            self.repository.set_phase_status(active.id, PhaseStatus.PAUSED)

    def _latest_successful_artifact(self, run: Run):
        output_ids = [
            step.outputArtifactId
            for step in run.steps
            if step.status is StepStatus.COMPLETED and step.outputArtifactId
        ]
        artifact_id = output_ids[-1] if output_ids else run.sourceArtifactId
        if artifact_id is None and run.originType is RunOriginType.TEXT_PROMPT:
            return None
        artifact = next((item for item in run.artifacts if item.id == artifact_id), None)
        if artifact is None:
            raise public_error("storage_failure", "The continuation input is unavailable.")
        return artifact

    def _fail_run(self, run_id: str) -> None:
        self.repository.transition(
            "runs",
            run_id,
            {RunStatus.RUNNING.value},
            RunStatus.FAILED.value,
            {"completed_at": now_iso()},
        )

    def _transition_run(
        self, run: Run, target: RunStatus, values: dict[str, object] | None = None
    ) -> None:
        if not can_transition_run(run.status, target):
            raise public_error(
                "invalid_transition", f"A {run.status.value} run cannot become {target.value}."
            )
        if not self.repository.transition("runs", run.id, {run.status.value}, target.value, values):
            raise public_error("run_active", "The run state changed before this request completed.")

    def _api_key(self, temporary_key: str | None) -> str:
        api_key = temporary_key or self.environment_api_key
        if not api_key and not isinstance(self.adapter, MockImageAdapter):
            raise public_error(
                "missing_api_key", "Configure OPENAI_API_KEY or enter a temporary key."
            )
        return api_key or "mock"

    def _require_run(self, run_id: str) -> Run:
        run = self.repository.get(run_id)
        if run is None:
            raise public_error("not_found", "The requested run was not found.")
        return run

    def _insert_artifact(
        self,
        run_id: str,
        step_id: str | None,
        image: StoredImage,
        kind: str,
        display_name: str,
    ) -> None:
        self.repository.insert(
            "artifacts",
            {
                "id": image.artifact_id,
                "run_id": run_id,
                "step_id": step_id,
                "kind": kind,
                "display_name": display_name,
                "media_type": image.media_type,
                "size_bytes": image.size_bytes,
                "width": image.width,
                "height": image.height,
                "storage_path": image.relative_path,
                "created_at": now_iso(),
            },
        )
