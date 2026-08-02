from __future__ import annotations

import time
import uuid
from pathlib import Path

from app.domain.models import Run, now_iso
from app.repositories.runs import RunRepository

from .errors import AppError, public_error
from .openai_adapter import OpenAIImageAdapter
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

    def create(
        self,
        upload: object,
        filename: str,
        media_type: str,
        name: str,
        prompt: str,
        model: str,
        temporary_key: str | None,
    ) -> Run:
        api_key = temporary_key or self.environment_api_key
        if not api_key and self.adapter.__class__.__name__ != "MockImageAdapter":
            raise public_error(
                "missing_api_key", "Configure OPENAI_API_KEY or enter a temporary key."
            )
        if not prompt.strip():
            raise public_error("validation_error", "A replication prompt is required.")
        source = self.storage.store_upload(upload, media_type)
        run_id, step_id = uuid.uuid4().hex, uuid.uuid4().hex
        created_at = now_iso()
        self.repository.insert(
            "runs",
            {
                "id": run_id,
                "name": name.strip() or "Untitled run",
                "status": "running",
                "source_file_name": filename,
                "source_artifact_id": source.artifact_id,
                "prompt": prompt.strip(),
                "model": model,
                "requested_iterations": 1,
                "completed_iterations": 0,
                "created_at": created_at,
                "started_at": created_at,
                "completed_at": None,
                "total_latency_ms": None,
            },
        )
        self._insert_artifact(run_id, None, source, "source", filename)
        self.repository.insert(
            "steps",
            {
                "id": step_id,
                "run_id": run_id,
                "step_index": 1,
                "status": "running",
                "input_artifact_id": source.artifact_id,
                "output_artifact_id": None,
                "model": model,
                "prompt_snapshot": prompt.strip(),
                "latency_ms": None,
                "retry_count": 0,
                "error_code": None,
                "error_message": None,
                "created_at": created_at,
                "completed_at": None,
            },
        )
        started = time.monotonic()
        try:
            result = self.adapter.edit(
                self.storage.resolve(source.relative_path), prompt.strip(), model, api_key or "mock"
            )
            generated = self.storage.store_generated(result.image_bytes)
            latency = round((time.monotonic() - started) * 1000)
            completed_at = now_iso()
            self._insert_artifact(
                run_id, step_id, generated, "generated", f"{Path(filename).stem}-generated.png"
            )
            self.repository.update(
                "steps",
                step_id,
                {
                    "status": "completed",
                    "output_artifact_id": generated.artifact_id,
                    "latency_ms": latency,
                    "retry_count": result.retry_count,
                    "completed_at": completed_at,
                },
            )
            self.repository.update(
                "runs",
                run_id,
                {
                    "status": "completed",
                    "completed_iterations": 1,
                    "completed_at": completed_at,
                    "total_latency_ms": latency,
                },
            )
        except AppError as error:
            completed_at = now_iso()
            latency = round((time.monotonic() - started) * 1000)
            self.repository.update(
                "steps",
                step_id,
                {
                    "status": "failed",
                    "latency_ms": latency,
                    "error_code": error.code,
                    "error_message": error.safe_message,
                    "completed_at": completed_at,
                },
            )
            self.repository.update(
                "runs",
                run_id,
                {"status": "failed", "completed_at": completed_at, "total_latency_ms": latency},
            )
            raise
        run = self.repository.get(run_id)
        if run is None:
            raise public_error("database_failure", "The saved run could not be loaded.")
        return run

    def _insert_artifact(
        self, run_id: str, step_id: str | None, image: StoredImage, kind: str, display_name: str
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
