from __future__ import annotations

import json
import uuid
from sqlite3 import Row
from typing import Any

from pydantic import TypeAdapter

from app.domain.models import (
    ExportArtifact,
    ExportFormat,
    ExportFrame,
    ExportScope,
    ExportSettings,
    ExportStatus,
    GenerationOperation,
    MediaExport,
    now_iso,
)

from .analysis import job_contract
from .database import Database

SETTINGS_ADAPTER = TypeAdapter(ExportSettings)


def frame_contract(row: Row) -> ExportFrame:
    return ExportFrame(
        exportId=row["export_id"],
        ordinal=row["ordinal"],
        artifactId=row["artifact_id"],
        artifactIdSnapshot=row["artifact_id_snapshot"],
        runIdSnapshot=row["run_id_snapshot"],
        runNameSnapshot=row["run_name_snapshot"],
        lineageId=row["lineage_id"],
        stepIndex=row["step_index"],
        label=row["label"],
        kind=row["kind"],
        operation=GenerationOperation(row["operation"]) if row["operation"] else None,
        promptSnapshot=row["prompt_snapshot"],
        width=row["width"],
        height=row["height"],
        mediaType=row["media_type"],
        branchBoundaryBefore=bool(row["branch_boundary_before"]),
        branchBoundaryLabel=row["branch_boundary_label"],
        phaseIdSnapshot=row["phase_id_snapshot"],
        phaseNameSnapshot=row["phase_name_snapshot"],
        phaseOrdinalSnapshot=row["phase_ordinal_snapshot"],
        phaseStepIndex=row["phase_step_index"],
        phaseBoundaryBefore=bool(row["phase_boundary_before"]),
        candidateBatchIdSnapshot=row["candidate_batch_id_snapshot"],
        candidateIdSnapshot=row["candidate_id_snapshot"],
        candidateOrdinalSnapshot=row["candidate_ordinal_snapshot"],
        candidateCountSnapshot=row["candidate_count_snapshot"],
        createdAt=row["created_at"],
    )


class ExportRepository:
    def __init__(self, database: Database) -> None:
        self.db = database

    def create(self, values: dict[str, Any], frames: list[dict[str, Any]]) -> MediaExport:
        job_id = uuid.uuid4().hex
        with self.db.connect() as connection:
            columns = ", ".join(values)
            placeholders = ", ".join("?" for _ in values)
            connection.execute(
                f"INSERT INTO exports ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            for frame in frames:
                frame_columns = ", ".join(frame)
                frame_placeholders = ", ".join("?" for _ in frame)
                connection.execute(
                    f"INSERT INTO export_frames ({frame_columns}) VALUES ({frame_placeholders})",
                    tuple(frame.values()),
                )
            connection.execute(
                """INSERT INTO local_jobs
                (id, run_id, lineage_id, export_id, kind, status, total_items,
                 completed_items, progress_percent, stage, message, created_at)
                VALUES (?, ?, ?, ?, 'mediaExport', 'queued', ?, 0, 0, 'queued', ?, ?)""",
                (
                    job_id,
                    values["source_run_id"],
                    values["lineage_id"],
                    values["id"],
                    values["frame_count"],
                    "Waiting for the local export worker.",
                    values["created_at"],
                ),
            )
        result = self.get(values["id"])
        assert result is not None
        return result

    def get(self, export_id: str) -> MediaExport | None:
        row = self.db.query_one("SELECT * FROM exports WHERE id = ?", (export_id,))
        if row is None:
            return None
        frames = [
            frame_contract(item)
            for item in self.db.query_all(
                "SELECT * FROM export_frames WHERE export_id = ? ORDER BY ordinal",
                (export_id,),
            )
        ]
        job_row = self.db.query_one(
            "SELECT * FROM local_jobs WHERE export_id = ? ORDER BY created_at DESC LIMIT 1",
            (export_id,),
        )
        artifact = None
        if row["output_storage_path"] and row["file_name"] and row["size_bytes"] is not None:
            preview = (
                f"/api/exports/{export_id}/content"
                if row["format"] != ExportFormat.SEQUENCE_ZIP.value
                else None
            )
            artifact = ExportArtifact(
                id=export_id,
                exportId=export_id,
                fileName=row["file_name"],
                mediaType=row["media_type"],
                sizeBytes=row["size_bytes"],
                width=row["width"],
                height=row["height"],
                durationMs=row["duration_ms"],
                frameCount=row["frame_count"],
                codec=row["codec"],
                createdAt=row["completed_at"] or row["created_at"],
                downloadUrl=f"/api/exports/{export_id}/download",
                previewUrl=preview,
            )
        status = ExportStatus(row["status"])
        return MediaExport(
            id=row["id"],
            sourceRunId=row["source_run_id"],
            lineageId=row["lineage_id"],
            sourceRunNameSnapshot=row["source_run_name_snapshot"],
            sourceLineageNameSnapshot=row["source_lineage_name_snapshot"],
            scope=ExportScope(row["scope"]),
            format=ExportFormat(row["format"]),
            status=status,
            settings=SETTINGS_ADAPTER.validate_python(json.loads(row["settings_json"])),
            settingsSchemaVersion=row["settings_schema_version"],
            sequenceProjectionVersion=row["sequence_projection_version"],
            frameCount=row["frame_count"],
            durationMs=row["duration_ms"],
            width=row["width"],
            height=row["height"],
            codec=row["codec"],
            renderTimeMs=row["render_time_ms"],
            encodeTimeMs=row["encode_time_ms"],
            errorCode=row["error_code"],
            errorMessage=row["error_message"],
            createdAt=row["created_at"],
            startedAt=row["started_at"],
            completedAt=row["completed_at"],
            frames=frames,
            artifact=artifact,
            job=job_contract(job_row) if job_row else None,
            retryAvailable=status in {ExportStatus.FAILED, ExportStatus.CANCELED}
            and all(frame.artifactId for frame in frames),
        )

    def list(self, run_id: str | None = None) -> list[MediaExport]:
        if run_id:
            rows = self.db.query_all(
                "SELECT id FROM exports WHERE source_run_id = ? ORDER BY created_at DESC",
                (run_id,),
            )
        else:
            rows = self.db.query_all("SELECT id FROM exports ORDER BY created_at DESC")
        return [item for row in rows if (item := self.get(row["id"]))]

    def update(self, export_id: str, **values: Any) -> None:
        assignments = ", ".join(f"{key} = ?" for key in values)
        self.db.execute(
            f"UPDATE exports SET {assignments} WHERE id = ?", (*values.values(), export_id)
        )

    def update_job(self, job_id: str, **values: Any) -> None:
        assignments = ", ".join(f"{key} = ?" for key in values)
        self.db.execute(
            f"UPDATE local_jobs SET {assignments} WHERE id = ?", (*values.values(), job_id)
        )

    def job(self, job_id: str):
        row = self.db.query_one("SELECT * FROM local_jobs WHERE id = ?", (job_id,))
        return job_contract(row) if row else None

    def request_cancel(self, export_id: str) -> MediaExport | None:
        item = self.get(export_id)
        if item and item.status in {ExportStatus.QUEUED, ExportStatus.RUNNING} and item.job:
            requested_at = now_iso()
            self.update_job(
                item.job.id,
                cancel_requested_at=requested_at,
                message="Cancel requested. The current local operation will stop safely.",
            )
            if item.status is ExportStatus.QUEUED:
                self.update(export_id, status="canceled", completed_at=requested_at)
                self.update_job(
                    item.job.id,
                    status="canceled",
                    stage="canceled",
                    progress_percent=0,
                    completed_at=requested_at,
                )
        return self.get(export_id)

    def create_retry_job(self, item: MediaExport) -> MediaExport:
        identifier = uuid.uuid4().hex
        created_at = now_iso()
        with self.db.connect() as connection:
            connection.execute(
                """UPDATE exports SET status = 'queued', error_code = NULL,
                error_message = NULL, started_at = NULL, completed_at = NULL WHERE id = ?""",
                (item.id,),
            )
            connection.execute(
                """INSERT INTO local_jobs
                (id, run_id, lineage_id, export_id, kind, status, total_items,
                 completed_items, progress_percent, stage, message, created_at)
                VALUES (?, ?, ?, ?, 'mediaExport', 'queued', ?, 0, 0, 'queued', ?, ?)""",
                (
                    identifier,
                    item.sourceRunId,
                    item.lineageId,
                    item.id,
                    item.frameCount,
                    "Waiting to retry the local export.",
                    created_at,
                ),
            )
        result = self.get(item.id)
        assert result is not None
        return result

    def active_references_run(self, run_id: str) -> bool:
        row = self.db.query_one(
            """SELECT 1 FROM export_frames JOIN exports ON exports.id = export_frames.export_id
            WHERE export_frames.run_id_snapshot = ? AND exports.status IN ('queued', 'running')
            LIMIT 1""",
            (run_id,),
        )
        return row is not None

    def artifact_storage_path(self, artifact_id: str) -> str | None:
        row = self.db.query_one("SELECT storage_path FROM artifacts WHERE id = ?", (artifact_id,))
        return row["storage_path"] if row else None

    def output_storage_path(self, export_id: str) -> str | None:
        row = self.db.query_one(
            "SELECT output_storage_path FROM exports WHERE id = ?", (export_id,)
        )
        return row["output_storage_path"] if row else None

    def delete_record(self, export_id: str) -> bool:
        with self.db.connect() as connection:
            row = connection.execute("SELECT 1 FROM exports WHERE id = ?", (export_id,)).fetchone()
            if row is None:
                return False
            connection.execute("DELETE FROM local_jobs WHERE export_id = ?", (export_id,))
            connection.execute("DELETE FROM exports WHERE id = ?", (export_id,))
            return True

    def recover_interrupted(self) -> list[str]:
        interrupted_at = now_iso()
        with self.db.connect() as connection:
            identifiers = [
                row["id"]
                for row in connection.execute(
                    "SELECT id FROM exports WHERE status IN ('queued', 'running')"
                ).fetchall()
            ]
            connection.execute(
                """UPDATE exports SET status = 'failed', error_code = 'interrupted',
                error_message = 'Export was interrupted by an application restart.',
                completed_at = ? WHERE status IN ('queued', 'running')""",
                (interrupted_at,),
            )
            connection.execute(
                """UPDATE local_jobs SET status = 'failed', stage = 'failed',
                error_code = 'interrupted',
                error_message = 'Export was interrupted by an application restart.',
                message = 'Export interrupted. Retry to use the saved frame snapshot.',
                completed_at = ? WHERE kind = 'mediaExport'
                AND status IN ('queued', 'running')""",
                (interrupted_at,),
            )
            return identifiers
