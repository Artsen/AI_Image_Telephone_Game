from __future__ import annotations

import uuid
from sqlite3 import Row

from app.domain.models import (
    ComparisonAnalysis,
    DriftMetrics,
    LocalAnalysisJob,
    LocalJobKind,
    LocalJobStatus,
    now_iso,
)

from .database import Database


def comparison_contract(row: Row, cached: bool = False) -> ComparisonAnalysis:
    return ComparisonAnalysis(
        id=row["id"],
        artifactAId=row["artifact_a_id"],
        artifactBId=row["artifact_b_id"],
        metrics=DriftMetrics(
            ssim=row["ssim"],
            pHashDistance=row["phash_distance"],
            pHashNormalized=row["phash_normalized"],
            colorDistance=row["color_distance"],
            edgeSimilarity=row["edge_similarity"],
            meanAbsoluteDifference=row["mean_absolute_difference"],
            driftIndex=row["drift_index"],
        ),
        metricVersion=row["metric_version"],
        normalizationVersion=row["normalization_version"],
        normalizedWidth=row["normalized_width"],
        normalizedHeight=row["normalized_height"],
        createdAt=row["created_at"],
        cached=cached,
    )


def job_contract(row: Row) -> LocalAnalysisJob:
    return LocalAnalysisJob(
        id=row["id"],
        runId=row["run_id"],
        lineageId=row["lineage_id"],
        exportId=row["export_id"],
        kind=LocalJobKind(row["kind"]),
        status=LocalJobStatus(row["status"]),
        totalItems=row["total_items"],
        completedItems=row["completed_items"],
        progressPercent=row["progress_percent"],
        stage=row["stage"],
        message=row["message"],
        errorCode=row["error_code"],
        errorMessage=row["error_message"],
        cancelRequestedAt=row["cancel_requested_at"],
        createdAt=row["created_at"],
        startedAt=row["started_at"],
        completedAt=row["completed_at"],
    )


class AnalysisRepository:
    def __init__(self, database: Database) -> None:
        self.db = database

    def comparison(
        self, a: str, b: str, metric: str, normalization: str
    ) -> ComparisonAnalysis | None:
        row = self.db.query_one(
            """SELECT * FROM comparisons WHERE artifact_a_id = ? AND artifact_b_id = ?
            AND metric_version = ? AND normalization_version = ?""",
            (a, b, metric, normalization),
        )
        return comparison_contract(row, cached=True) if row else None

    def add_comparison(self, values: dict) -> ComparisonAnalysis:
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self.db.connect() as connection:
            connection.execute(
                f"INSERT OR IGNORE INTO comparisons ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
        result = self.comparison(
            values["artifact_a_id"],
            values["artifact_b_id"],
            values["metric_version"],
            values["normalization_version"],
        )
        assert result is not None
        result.cached = False
        return result

    def create_job(self, run_id: str, total: int) -> LocalAnalysisJob:
        identifier = uuid.uuid4().hex
        self.db.execute(
            """INSERT INTO local_jobs (id, run_id, kind, status, total_items, completed_items,
            progress_percent, stage, message, created_at)
            VALUES (?, ?, 'driftAnalysis', 'queued', ?, 0, 0, 'queued', ?, ?)""",
            (identifier, run_id, total, "Waiting for local analysis.", now_iso()),
        )
        return self.job(identifier)

    def job(self, job_id: str) -> LocalAnalysisJob | None:
        row = self.db.query_one("SELECT * FROM local_jobs WHERE id = ?", (job_id,))
        return job_contract(row) if row else None

    def latest_job(self, run_id: str) -> LocalAnalysisJob | None:
        row = self.db.query_one(
            """SELECT * FROM local_jobs WHERE run_id = ? AND kind = 'driftAnalysis'
            ORDER BY created_at DESC LIMIT 1""",
            (run_id,),
        )
        return job_contract(row) if row else None

    def update_job(self, job_id: str, **values) -> None:
        assignments = ", ".join(f"{key} = ?" for key in values)
        self.db.execute(
            f"UPDATE local_jobs SET {assignments} WHERE id = ?", (*values.values(), job_id)
        )

    def request_cancel(self, job_id: str) -> LocalAnalysisJob | None:
        job = self.job(job_id)
        if job and job.status in {LocalJobStatus.QUEUED, LocalJobStatus.RUNNING}:
            self.update_job(job_id, cancel_requested_at=now_iso())
        return self.job(job_id)
