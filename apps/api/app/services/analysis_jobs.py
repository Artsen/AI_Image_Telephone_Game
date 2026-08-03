from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from app.domain.models import DriftPoint, DriftSeries, LocalAnalysisJob, LocalJobStatus, now_iso
from app.repositories.analysis import AnalysisRepository

from .comparison import ComparisonService
from .errors import public_error
from .lineage import LineageService


class AnalysisJobService:
    def __init__(
        self,
        repository: AnalysisRepository,
        lineage: LineageService,
        comparisons: ComparisonService,
    ) -> None:
        self.repository = repository
        self.lineage = lineage
        self.comparisons = comparisons
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="drift-analysis")
        self._active: set[str] = set()
        self._lock = Lock()

    def start(self, run_id: str) -> LocalAnalysisJob:
        sequence = self.lineage.sequence(run_id, "lineagePath")
        total = max(0, len(sequence.frames) - 1) * 2
        existing = self.repository.latest_job(run_id)
        if existing and existing.status in {LocalJobStatus.QUEUED, LocalJobStatus.RUNNING}:
            return existing
        job = self.repository.create_job(run_id, total)
        with self._lock:
            self._active.add(job.id)
        self.executor.submit(self._execute, job.id, run_id)
        return job

    def get(self, job_id: str) -> LocalAnalysisJob:
        job = self.repository.job(job_id)
        if job is None:
            raise public_error("not_found", "The requested local analysis job was not found.")
        return job

    def cancel(self, job_id: str) -> LocalAnalysisJob:
        job = self.repository.request_cancel(job_id)
        if job is None:
            raise public_error("not_found", "The requested local analysis job was not found.")
        return job

    def series(self, run_id: str) -> DriftSeries:
        sequence = self.lineage.sequence(run_id, "lineagePath")
        points: list[DriftPoint] = []
        source = sequence.frames[0] if sequence.frames else None
        for index, frame in enumerate(sequence.frames):
            previous = (
                self._cached(sequence.frames[index - 1].artifactId, frame.artifactId)
                if index
                else None
            )
            source_result = (
                self._cached(source.artifactId, frame.artifactId) if source and index else None
            )
            points.append(
                DriftPoint(
                    frame=frame,
                    previous=previous,
                    source=source_result,
                    baseline=source_result,
                )
            )
        return DriftSeries(
            runId=run_id,
            sequence=sequence,
            points=points,
            job=self.repository.latest_job(run_id),
        )

    def shutdown(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=False)

    def _cached(self, a: str, b: str):
        from .comparison import METRIC_VERSION, NORMALIZATION_VERSION

        left, right = sorted((a, b))
        return self.repository.comparison(left, right, METRIC_VERSION, NORMALIZATION_VERSION)

    def _execute(self, job_id: str, run_id: str) -> None:
        try:
            self.repository.update_job(
                job_id,
                status="running",
                stage="analyzing",
                message="Comparing sequence frames.",
                started_at=now_iso(),
            )
            sequence = self.lineage.sequence(run_id, "lineagePath")
            source = sequence.frames[0] if sequence.frames else None
            pairs = []
            for index in range(1, len(sequence.frames)):
                pairs.append(
                    (sequence.frames[index - 1].artifactId, sequence.frames[index].artifactId)
                )
                if source:
                    pairs.append((source.artifactId, sequence.frames[index].artifactId))
            for completed, pair in enumerate(pairs, start=1):
                job = self.repository.job(job_id)
                if job is None or job.cancelRequestedAt:
                    self.repository.update_job(job_id, status="canceled", completed_at=now_iso())
                    return
                self.comparisons.compare(*pair)
                progress = round((completed / len(pairs)) * 100) if pairs else 100
                self.repository.update_job(
                    job_id, completed_items=completed, progress_percent=progress
                )
            self.repository.update_job(
                job_id,
                status="completed",
                stage="completed",
                message="Drift analysis completed.",
                progress_percent=100,
                completed_at=now_iso(),
            )
        except Exception as error:
            self.repository.update_job(
                job_id,
                status="failed",
                stage="failed",
                message="Drift analysis failed.",
                error_code="analysis_failed",
                completed_at=now_iso(),
                error_message=str(error)[:500],
            )
        finally:
            with self._lock:
                self._active.discard(job_id)
