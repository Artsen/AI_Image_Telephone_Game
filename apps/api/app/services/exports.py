from __future__ import annotations

import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from app.domain.models import (
    AnimatedWebpExportSettings,
    ContactSheetExportSettings,
    ExportDeleteResponse,
    ExportFormat,
    ExportPreviewRequest,
    ExportSettings,
    ExportStatus,
    GifExportSettings,
    MediaExport,
    Mp4ExportSettings,
    ResolutionMode,
    SequenceZipExportSettings,
    now_iso,
)
from app.repositories.exports import ExportRepository
from app.repositories.runs import RunRepository

from .errors import AppError, public_error
from .export_encoders import (
    EncodeResult,
    encode_animated_webp,
    encode_contact_sheet,
    encode_gif,
    encode_mp4,
    encode_sequence_zip,
    frame_durations,
    safe_output_name,
)
from .ffmpeg import FORMAT_LIMITS, MAX_DURATION_MS, MAX_FRAMES, ExportCapabilityService
from .frame_renderer import FrameRenderer, RenderOptions
from .lineage import LineageService
from .storage import StorageService

SETTINGS_SCHEMA_VERSION = "image-telephone-export-settings-v2"
SEQUENCE_PROJECTION_VERSION = "image-telephone-sequence-v2"
ANIMATION_FORMATS = {
    ExportFormat.MP4,
    ExportFormat.GIF,
    ExportFormat.ANIMATED_WEBP,
}


class ExportService:
    def __init__(
        self,
        repository: ExportRepository,
        runs: RunRepository,
        lineage: LineageService,
        storage: StorageService,
        capabilities: ExportCapabilityService,
        renderer: FrameRenderer,
        workers: int = 1,
        max_output_bytes: int = 512 * 1024 * 1024,
        max_duration_seconds: int = 300,
    ) -> None:
        self.repository = repository
        self.runs = runs
        self.lineage = lineage
        self.storage = storage
        self.capabilities = capabilities
        self.renderer = renderer
        self.max_output_bytes = max_output_bytes
        self.max_duration_ms = min(MAX_DURATION_MS, max_duration_seconds * 1000)
        self.executor = ThreadPoolExecutor(
            max_workers=max(1, workers), thread_name_prefix="media-export"
        )
        self._active: set[str] = set()
        self._lock = Lock()

    def create(self, run_id: str, settings: ExportSettings) -> MediaExport:
        run = self.runs.get(run_id)
        if run is None:
            raise public_error("not_found", "The selected source run was not found.")
        projection = self.lineage.sequence(run_id, settings.sequenceScope.value)
        if not projection.frames:
            raise public_error("export_empty", "The selected sequence has no completed frames.")
        end = settings.endFrameIndex
        if end is None:
            end = len(projection.frames) - 1
        if settings.startFrameIndex > end or end >= len(projection.frames):
            raise public_error("validation_error", "The selected frame range does not exist.")
        selected = projection.frames[settings.startFrameIndex : end + 1]
        if len(selected) > MAX_FRAMES:
            raise public_error("export_limit", f"Exports support at most {MAX_FRAMES} frames.")
        if settings.format in ANIMATION_FORMATS and len(selected) < 2:
            raise public_error(
                "export_frame_count", "Animated exports require at least two frames."
            )
        settings = settings.model_copy(update={"endFrameIndex": end})
        normalized, width, height = self._normalize_settings(settings, selected)
        duration = (
            len(selected) * normalized.frameDurationMs
            + normalized.firstFrameHoldMs
            + normalized.lastFrameHoldMs
            if normalized.format in ANIMATION_FORMATS
            else None
        )
        if duration is not None and duration > self.max_duration_ms:
            raise public_error("export_limit", "The requested animation exceeds five minutes.")
        self._validate_capability(normalized, width, height)
        source_bytes = 0
        for frame in selected:
            path = self.repository.artifact_storage_path(frame.artifactId)
            if path is None:
                raise public_error(
                    "source_missing", "A selected source frame is no longer available."
                )
            try:
                source_bytes += self.storage.resolve(path).stat().st_size
            except OSError as error:
                raise public_error(
                    "source_missing", "A selected source frame is unavailable."
                ) from error
        if normalized.format is ExportFormat.SEQUENCE_ZIP and source_bytes > self.max_output_bytes:
            raise public_error("export_limit", "The selected original frames exceed the ZIP limit.")
        working_set = width * height * 4
        try:
            if shutil.disk_usage(self.storage.root).free < max(source_bytes, working_set) * 2:
                raise public_error(
                    "storage_limit", "There is not enough free disk space for this export."
                )
        except OSError:
            pass

        export_id = uuid.uuid4().hex
        created_at = now_iso()
        boundaries = {item.afterFrameIndex + 1: item.childRunName for item in projection.boundaries}
        frame_values: list[dict[str, object]] = []
        for ordinal, frame in enumerate(selected):
            original_index = settings.startFrameIndex + ordinal
            boundary_label = boundaries.get(original_index)
            frame_values.append(
                {
                    "export_id": export_id,
                    "ordinal": ordinal,
                    "artifact_id": frame.artifactId,
                    "artifact_id_snapshot": frame.artifactId,
                    "run_id_snapshot": frame.runId,
                    "run_name_snapshot": frame.runName,
                    "lineage_id": frame.lineageId,
                    "step_index": frame.stepIndex,
                    "label": frame.label,
                    "kind": frame.kind,
                    "operation": frame.operation.value if frame.operation else None,
                    "prompt_snapshot": frame.promptSnapshot,
                    "width": frame.width,
                    "height": frame.height,
                    "media_type": frame.mediaType,
                    "branch_boundary_before": int(boundary_label is not None),
                    "branch_boundary_label": boundary_label,
                    "phase_id_snapshot": frame.phaseId,
                    "phase_name_snapshot": frame.phaseName,
                    "phase_ordinal_snapshot": frame.phaseOrdinal,
                    "phase_step_index": frame.phaseStepIndex,
                    "phase_boundary_before": int(frame.phaseBoundaryBefore),
                    "candidate_batch_id_snapshot": frame.candidateBatchId,
                    "candidate_id_snapshot": frame.candidateId,
                    "candidate_ordinal_snapshot": frame.candidateOrdinal,
                    "candidate_count_snapshot": (
                        next(
                            (
                                batch.candidateCount
                                for batch in run.candidateBatches
                                if batch.id == frame.candidateBatchId
                            ),
                            None,
                        )
                    ),
                    "created_at": frame.createdAt,
                }
            )
        values = {
            "id": export_id,
            "source_run_id": run.id,
            "lineage_id": run.lineageId,
            "source_run_name_snapshot": run.name,
            "source_lineage_name_snapshot": None,
            "scope": normalized.sequenceScope.value,
            "format": normalized.format.value,
            "status": ExportStatus.QUEUED.value,
            "settings_json": normalized.model_dump_json(),
            "settings_schema_version": SETTINGS_SCHEMA_VERSION,
            "sequence_projection_version": SEQUENCE_PROJECTION_VERSION,
            "frame_count": len(selected),
            "duration_ms": duration,
            "output_storage_path": None,
            "media_type": None,
            "file_name": None,
            "size_bytes": None,
            "width": width,
            "height": height,
            "codec": None,
            "render_time_ms": None,
            "encode_time_ms": None,
            "error_code": None,
            "error_message": None,
            "created_at": created_at,
            "started_at": None,
            "completed_at": None,
        }
        item = self.repository.create(values, frame_values)
        self._submit(item)
        return item

    def get(self, export_id: str) -> MediaExport:
        item = self.repository.get(export_id)
        if item is None:
            raise public_error("not_found", "The requested export was not found.")
        return item

    def list(self, run_id: str | None = None) -> list[MediaExport]:
        return self.repository.list(run_id)

    def cancel(self, export_id: str) -> MediaExport:
        item = self.repository.request_cancel(export_id)
        if item is None:
            raise public_error("not_found", "The requested export was not found.")
        return item

    def retry(self, export_id: str) -> MediaExport:
        item = self.get(export_id)
        if item.status not in {ExportStatus.FAILED, ExportStatus.CANCELED}:
            raise public_error("export_active", "Only failed or canceled exports can be retried.")
        if not all(frame.artifactId for frame in item.frames):
            raise public_error(
                "source_missing",
                "Required source frames were deleted. Create a new export from an available run.",
            )
        self._validate_capability(item.settings, item.width or 0, item.height or 0)
        retried = self.repository.create_retry_job(item)
        self._submit(retried)
        return retried

    def delete(self, export_id: str) -> ExportDeleteResponse:
        item = self.get(export_id)
        if item.status in {ExportStatus.QUEUED, ExportStatus.RUNNING}:
            raise public_error("export_active", "Cancel the active export before deleting it.")
        relative_path = self.repository.output_storage_path(export_id)
        staged = self.storage.stage_export_deletion(export_id, relative_path)
        try:
            if not self.repository.delete_record(export_id):
                raise public_error("not_found", "The requested export was not found.")
        except Exception:
            self.storage.restore_staged(staged)
            raise
        cleanup = self.storage.finalize_export_deletion(export_id)
        return ExportDeleteResponse(
            exportId=export_id,
            deleted=True,
            deletedFiles=len(staged),
            cleanupPending=not cleanup,
        )

    def preview(self, request: ExportPreviewRequest) -> bytes:
        sequence = self.lineage.sequence(request.runId, request.sequenceScope.value)
        if request.frameOrdinal >= len(sequence.frames):
            raise public_error("validation_error", "The selected preview frame does not exist.")
        frame = sequence.frames[request.frameOrdinal]
        boundary = next(
            (
                item
                for item in sequence.boundaries
                if item.afterFrameIndex + 1 == request.frameOrdinal
            ),
            None,
        )
        frame = frame.model_copy(
            update={
                "branchBoundaryBefore": boundary is not None,
                "branchBoundaryLabel": boundary.childRunName if boundary else None,
            }
        )
        path = self.repository.artifact_storage_path(frame.artifactId)
        if path is None:
            raise public_error("source_missing", "The selected preview frame is unavailable.")
        temporary = self.storage.prepare_export(f"preview-{uuid.uuid4().hex}")
        try:
            target = temporary / "preview.png"
            self.renderer.render(
                frame,
                path,
                target,
                RenderOptions(
                    request.width,
                    request.height,
                    request.fitMode,
                    request.backgroundColor,
                    request.includeFrameLabels,
                    request.includeBranchLabels,
                    request.includePromptCaptions,
                    request.promptCaptionMaxCharacters,
                    request.includePhaseLabels,
                ),
            )
            return target.read_bytes()
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def shutdown(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=False)

    def _submit(self, item: MediaExport) -> None:
        if not item.job:
            return
        with self._lock:
            if item.id in self._active:
                return
            self._active.add(item.id)
        self.executor.submit(self._execute, item.id, item.job.id)

    def _execute(self, export_id: str, job_id: str) -> None:
        temporary: Path | None = None
        try:
            item = self.get(export_id)
            if item.status is ExportStatus.CANCELED or self._canceled(job_id):
                return
            started_at = now_iso()
            self.repository.update(export_id, status="running", started_at=started_at)
            self.repository.update_job(
                job_id,
                status="running",
                stage="snapshotting",
                message="Loading the saved sequence snapshot.",
                started_at=started_at,
                progress_percent=2,
            )
            temporary = self.storage.prepare_export(export_id)
            source_paths: list[Path] = []
            for frame in item.frames:
                if not frame.artifactId:
                    raise public_error("source_missing", "A required source frame was deleted.")
                relative = self.repository.artifact_storage_path(frame.artifactId)
                if relative is None:
                    raise public_error("source_missing", "A required source frame was deleted.")
                source_paths.append(self.storage.resolve(relative))

            needs_render = not (
                isinstance(item.settings, SequenceZipExportSettings)
                and item.settings.frameMode == "original"
                and not item.settings.includeContactSheet
            )
            rendered: list[Path] = []
            render_started = time.monotonic()
            if needs_render:
                self.repository.update_job(
                    job_id, stage="renderingFrames", message="Rendering normalized frames."
                )
                render_width, render_height = self._render_dimensions(item)
                for index, (frame, source) in enumerate(
                    zip(item.frames, source_paths, strict=True)
                ):
                    if self._canceled(job_id):
                        raise InterruptedError("Export canceled while rendering frames.")
                    target = temporary / f"frame-{index:04d}.png"
                    self.renderer.render(
                        frame,
                        source.relative_to(self.storage.root).as_posix(),
                        target,
                        RenderOptions(
                            render_width,
                            render_height,
                            item.settings.fitMode,
                            item.settings.backgroundColor,
                            item.settings.includeFrameLabels,
                            item.settings.includeBranchLabels,
                            item.settings.includePromptCaptions
                            or (
                                isinstance(item.settings, ContactSheetExportSettings)
                                and item.settings.includePromptExcerpts
                            ),
                            item.settings.promptCaptionMaxCharacters,
                            item.settings.includePhaseLabels,
                        ),
                    )
                    rendered.append(target)
                    progress = 5 + round(((index + 1) / len(item.frames)) * 55)
                    self.repository.update_job(
                        job_id,
                        completed_items=index + 1,
                        progress_percent=progress,
                        message=f"Rendered frame {index + 1} of {len(item.frames)}.",
                    )
            render_ms = round((time.monotonic() - render_started) * 1000)
            self.repository.update_job(
                job_id, stage="encoding", message="Encoding the export.", progress_percent=62
            )
            encode_started = time.monotonic()
            result = self._encode(item, source_paths, rendered, temporary, job_id)
            encode_ms = round((time.monotonic() - encode_started) * 1000)
            if self._canceled(job_id):
                result.path.unlink(missing_ok=True)
                raise InterruptedError("Export canceled after encoding.")
            self.repository.update_job(
                job_id, stage="validating", message="Validating the output.", progress_percent=96
            )
            if not result.path.is_file() or result.path.stat().st_size == 0:
                raise OSError("The encoder did not produce a valid output file.")
            if result.path.stat().st_size > self.max_output_bytes:
                raise public_error(
                    "export_limit", "The completed export exceeds the file-size limit."
                )
            self.repository.update_job(
                job_id, stage="finalizing", message="Moving the output into managed storage."
            )
            file_name = result.path.name
            relative = self.storage.finalize_export(export_id, result.path, file_name)
            completed_at = now_iso()
            self.repository.update(
                export_id,
                status="completed",
                output_storage_path=relative,
                media_type=result.media_type,
                file_name=file_name,
                size_bytes=self.storage.resolve(relative).stat().st_size,
                width=result.width,
                height=result.height,
                duration_ms=result.duration_ms,
                codec=result.codec,
                render_time_ms=render_ms,
                encode_time_ms=encode_ms,
                completed_at=completed_at,
            )
            self.repository.update_job(
                job_id,
                status="completed",
                stage="completed",
                message=f"Export completed locally in {render_ms + encode_ms} ms.",
                progress_percent=100,
                completed_items=item.frameCount,
                completed_at=completed_at,
            )
        except InterruptedError:
            completed_at = now_iso()
            self.repository.update(export_id, status="canceled", completed_at=completed_at)
            self.repository.update_job(
                job_id,
                status="canceled",
                stage="canceled",
                message="Export canceled. Partial output was removed.",
                completed_at=completed_at,
            )
        except Exception as error:
            failure = error if isinstance(error, AppError) else None
            code = failure.code if failure else "export_failed"
            message = failure.safe_message if failure else "The local export failed unexpectedly."
            completed_at = now_iso()
            self.repository.update(
                export_id,
                status="failed",
                error_code=code,
                error_message=message,
                completed_at=completed_at,
            )
            self.repository.update_job(
                job_id,
                status="failed",
                stage="failed",
                message=message,
                error_code=code,
                error_message=message,
                completed_at=completed_at,
            )
        finally:
            self.storage.cleanup_export_temporary(export_id)
            with self._lock:
                self._active.discard(export_id)

    def _encode(
        self,
        item: MediaExport,
        source_paths: list[Path],
        rendered: list[Path],
        temporary: Path,
        job_id: str,
    ) -> EncodeResult:
        settings = item.settings
        durations = frame_durations(
            item.frameCount,
            settings.frameDurationMs,
            settings.firstFrameHoldMs,
            settings.lastFrameHoldMs,
        )
        name = safe_output_name(settings.outputName)

        def canceled() -> bool:
            return self._canceled(job_id)

        def progress(value: int, message: str) -> None:
            self.repository.update_job(
                job_id,
                progress_percent=62 + round(min(100, max(0, value)) * 0.33),
                message=message,
            )

        if isinstance(settings, GifExportSettings):
            return encode_gif(rendered, temporary / f"{name}.gif", settings, durations, canceled)
        if isinstance(settings, AnimatedWebpExportSettings):
            return encode_animated_webp(
                rendered, temporary / f"{name}.webp", settings, durations, canceled
            )
        if isinstance(settings, Mp4ExportSettings):
            return encode_mp4(
                rendered,
                temporary / f"{name}.mp4",
                settings,
                durations,
                self.capabilities.ffmpeg,
                canceled,
                progress,
            )
        if isinstance(settings, ContactSheetExportSettings):
            extension = "jpg" if settings.outputFormat == "jpeg" else "png"
            return encode_contact_sheet(
                rendered,
                temporary / f"{name}.{extension}",
                settings,
                item.sourceRunNameSnapshot,
                canceled,
                progress,
            )
        contact_sheet = None
        if settings.includeContactSheet:
            contact_settings = ContactSheetExportSettings(
                sequenceScope=settings.sequenceScope,
                width=settings.width,
                height=settings.height,
                fitMode=settings.fitMode,
                backgroundColor=settings.backgroundColor,
                includeFrameLabels=settings.includeFrameLabels,
                includeBranchLabels=settings.includeBranchLabels,
                includePromptCaptions=settings.includePromptCaptions,
            )
            contact_sheet = temporary / "contact-sheet.png"
            encode_contact_sheet(
                rendered,
                contact_sheet,
                contact_settings,
                item.sourceRunNameSnapshot,
                canceled,
                progress,
            )
        assert isinstance(settings, SequenceZipExportSettings)
        return encode_sequence_zip(
            temporary / f"{name}.zip",
            settings,
            item.frames,
            source_paths,
            rendered,
            item.id,
            item.sourceRunNameSnapshot,
            item.createdAt,
            canceled,
            progress,
            telemetry={"processing": "local", "providerCostMicroUsd": 0},
            contact_sheet=contact_sheet,
        )

    def _normalize_settings(
        self, settings: ExportSettings, frames
    ) -> tuple[ExportSettings, int, int]:
        if settings.resolutionMode is ResolutionMode.SOURCE_MAXIMUM:
            width = max(frame.width for frame in frames)
            height = max(frame.height for frame in frames)
        else:
            if settings.width is None or settings.height is None:
                raise public_error("validation_error", "Export width and height are required.")
            width, height = settings.width, settings.height
        if settings.format is ExportFormat.MP4 and (width % 2 or height % 2):
            if settings.resolutionMode is ResolutionMode.SOURCE_MAXIMUM:
                width -= width % 2
                height -= height % 2
            else:
                raise public_error(
                    "validation_error", "MP4 width and height must be even for H.264 playback."
                )
        normalized = settings.model_copy(
            update={"width": width, "height": height, "endFrameIndex": settings.endFrameIndex}
        )
        return normalized, width, height

    def _validate_capability(self, settings: ExportSettings, width: int, height: int) -> None:
        public = self.capabilities.public()
        capability = next(item for item in public.formats if item.format is settings.format)
        if not capability.available:
            raise public_error(
                "capability_unavailable", capability.reason or "This export format is unavailable."
            )
        if width < 64 or height < 64 or width * height > FORMAT_LIMITS[settings.format][0]:
            raise public_error("export_limit", "The requested export resolution is not supported.")

    def _render_dimensions(self, item: MediaExport) -> tuple[int, int]:
        if isinstance(item.settings, ContactSheetExportSettings):
            width = item.settings.cellWidth
            aspect = (item.height or 720) / max(1, item.width or 1280)
            return width, max(64, round(width * aspect))
        return item.width or 1280, item.height or 720

    def _canceled(self, job_id: str) -> bool:
        job = self.repository.job(job_id)
        return job is None or job.cancelRequestedAt is not None or job.status.value == "canceled"
