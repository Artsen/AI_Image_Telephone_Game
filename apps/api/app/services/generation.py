from __future__ import annotations

import time
import uuid
from pathlib import Path

from app.domain.models import (
    DeleteRunResponse,
    Run,
    RunStatus,
    StepStatus,
    now_iso,
)
from app.domain.state import can_transition_run
from app.repositories.runs import RunRepository

from .errors import AppError, public_error
from .openai_adapter import MODELS, OpenAIImageAdapter
from .storage import StorageService, StoredImage


class GenerationService:
    def __init__(
        self,
        repository: RunRepository,
        storage: StorageService,
        adapter: OpenAIImageAdapter,
        environment_api_key: str | None,
    ) -> None:
        self.repository = repository
        self.storage = storage
        self.adapter = adapter
        self.environment_api_key = environment_api_key

    def create_draft(
        self,
        upload: object,
        filename: str,
        media_type: str,
        name: str,
        prompt: str,
        model: str,
        iterations: int,
    ) -> Run:
        if not 1 <= iterations <= 50:
            raise public_error("validation_error", "Choose between 1 and 50 iterations.")
        if not prompt.strip():
            raise public_error("validation_error", "A replication prompt is required.")
        if model not in {item.id for item in MODELS}:
            raise public_error("validation_error", "The selected image model is not supported.")
        source = self.storage.store_upload(upload, media_type)
        run_id = uuid.uuid4().hex
        created_at = now_iso()
        self.repository.insert(
            "runs",
            {
                "id": run_id,
                "name": name.strip() or "Untitled run",
                "status": RunStatus.DRAFT.value,
                "source_file_name": filename,
                "source_artifact_id": source.artifact_id,
                "prompt": prompt.strip(),
                "model": model,
                "requested_iterations": iterations,
                "completed_iterations": 0,
                "created_at": created_at,
                "started_at": None,
                "completed_at": None,
                "total_latency_ms": 0,
            },
        )
        self._insert_artifact(run_id, None, source, "source", filename)
        return self._require_run(run_id)

    def queue_start(self, run_id: str, temporary_key: str | None) -> tuple[Run, str]:
        api_key = self._api_key(temporary_key)
        run = self._require_run(run_id)
        self._transition_run(run, RunStatus.QUEUED, {"completed_at": None})
        return self._require_run(run_id), api_key

    def queue_continuation(
        self, run_id: str, additional_iterations: int, temporary_key: str | None
    ) -> tuple[Run, str]:
        if not 1 <= additional_iterations <= 50:
            raise public_error("validation_error", "Add between 1 and 50 iterations.")
        api_key = self._api_key(temporary_key)
        run = self._require_run(run_id)
        if run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
            raise public_error("run_active", "This run is already processing.")
        if run.status not in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELED}:
            raise public_error("invalid_transition", "This run cannot be continued yet.")
        self._transition_run(
            run,
            RunStatus.QUEUED,
            {
                "requested_iterations": run.requestedIterations + additional_iterations,
                "completed_at": None,
            },
        )
        return self._require_run(run_id), api_key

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
            if run.completedIterations >= run.requestedIterations:
                self.repository.transition(
                    "runs",
                    run_id,
                    {RunStatus.RUNNING.value},
                    RunStatus.COMPLETED.value,
                    {"completed_at": now_iso()},
                )
                return
            try:
                self._execute_step(run, api_key)
            except AppError:
                self._fail_run(run.id)
                return
            if self._require_run(run_id).status is RunStatus.FAILED:
                return

    def delete(self, run_id: str) -> DeleteRunResponse:
        run = self._require_run(run_id)
        if run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
            raise public_error("run_active", "Stop the active run before deleting it.")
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
        input_artifact = self._latest_successful_artifact(run)
        stored = self.repository.artifact_path(input_artifact.id)
        if stored is None:
            self._fail_run(run.id, "storage_failure", "The continuation input is unavailable.")
            return
        step_id = uuid.uuid4().hex
        step_index = self.repository.next_step_index(run.id)
        queued_at = now_iso()
        self.repository.insert(
            "steps",
            {
                "id": step_id,
                "run_id": run.id,
                "step_index": step_index,
                "status": StepStatus.QUEUED.value,
                "input_artifact_id": input_artifact.id,
                "output_artifact_id": None,
                "model": run.model,
                "prompt_snapshot": run.prompt,
                "latency_ms": None,
                "retry_count": 0,
                "error_code": None,
                "error_message": None,
                "created_at": queued_at,
                "started_at": None,
                "completed_at": None,
            },
        )
        started_at = now_iso()
        self.repository.transition(
            "steps",
            step_id,
            {StepStatus.QUEUED.value},
            StepStatus.RUNNING.value,
            {"started_at": started_at},
        )
        started = time.monotonic()
        try:
            result = self.adapter.edit(
                self.storage.resolve(stored[1]), run.prompt, run.model, api_key
            )
            generated = self.storage.store_generated(result.image_bytes)
            latency = round((time.monotonic() - started) * 1000)
            completed_at = now_iso()
            self._insert_artifact(
                run.id,
                step_id,
                generated,
                "generated",
                f"{Path(run.sourceFileName).stem}-step-{step_index}.png",
            )
            self.repository.transition(
                "steps",
                step_id,
                {StepStatus.RUNNING.value},
                StepStatus.COMPLETED.value,
                {
                    "output_artifact_id": generated.artifact_id,
                    "latency_ms": latency,
                    "retry_count": result.retry_count,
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
                },
            )
        except Exception as error:
            failure = (
                error
                if isinstance(error, AppError)
                else public_error("provider_service", "The image provider failed unexpectedly.")
            )
            latency = round((time.monotonic() - started) * 1000)
            completed_at = now_iso()
            self.repository.transition(
                "steps",
                step_id,
                {StepStatus.RUNNING.value},
                StepStatus.FAILED.value,
                {
                    "latency_ms": latency,
                    "error_code": failure.code,
                    "error_message": failure.safe_message,
                    "completed_at": completed_at,
                },
            )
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

    def _latest_successful_artifact(self, run: Run):
        output_ids = [
            step.outputArtifactId
            for step in run.steps
            if step.status is StepStatus.COMPLETED and step.outputArtifactId
        ]
        artifact_id = output_ids[-1] if output_ids else run.sourceArtifactId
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
        if not api_key and self.adapter.__class__.__name__ != "MockImageAdapter":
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
