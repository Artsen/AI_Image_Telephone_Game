from __future__ import annotations

import uuid

from app.domain.models import (
    BranchRunRequest,
    CandidateBranchRequest,
    CreateRunPhaseRequest,
    FrameReference,
    GenerationOperation,
    Lineage,
    PhaseBoundary,
    Run,
    RunOriginType,
    SequenceBoundary,
    SequenceProjection,
    StepStatus,
    now_iso,
)
from app.repositories.candidates import CandidateRepository
from app.repositories.runs import RunRepository

from .capabilities import legacy_settings, normalize_settings
from .errors import public_error
from .phases import phase_values
from .pricing import PricingService
from .storage import StorageService


class LineageService:
    def __init__(
        self,
        repository: RunRepository,
        storage: StorageService,
        pricing: PricingService,
        candidates: CandidateRepository | None = None,
    ) -> None:
        self.repository = repository
        self.storage = storage
        self.pricing = pricing
        self.candidates = candidates

    def create_branch(self, source_run_id: str, request: BranchRunRequest) -> Run:
        parent = self._run(source_run_id)
        row = self.repository.artifact_row(request.artifactId)
        if row is None or row["run_id"] != parent.id:
            raise public_error("not_found", "The selected branch frame was not found in this run.")
        step = next(
            (item for item in parent.steps if item.outputArtifactId == request.artifactId), None
        )
        if request.artifactId != parent.sourceArtifactId and (
            step is None or step.status is not StepStatus.COMPLETED
        ):
            raise public_error(
                "invalid_branch_source", "Only successful frames can start a branch."
            )

        if request.settings:
            settings = normalize_settings(request.settings)
        elif any((request.model, request.size, request.quality, request.outputFormat)):
            settings = legacy_settings(
                request.model or parent.model,
                request.size or parent.size,
                request.quality or parent.quality,
                request.outputFormat or parent.outputFormat,
            )
        else:
            settings = parent.settings

        copied = self.storage.copy_as_source(row["storage_path"], row["media_type"])
        run_id = uuid.uuid4().hex
        created_at = now_iso()
        frame_label = "Source" if step is None else f"Step {step.index}"
        prompt = (request.prompt if request.prompt is not None else parent.prompt).strip()
        if not prompt:
            raise public_error("validation_error", "A replication prompt is required.")
        run_values = {
            "id": run_id,
            "name": (request.name or f"{parent.name} branch").strip(),
            "status": "draft",
            "source_file_name": row["display_name"],
            "source_artifact_id": copied.artifact_id,
            "origin_type": RunOriginType.BRANCH.value,
            "lineage_id": parent.lineageId,
            "parent_run_id": parent.id,
            "branch_source_artifact_id": request.artifactId,
            "branch_source_run_id_snapshot": parent.id,
            "branch_source_run_name_snapshot": parent.name,
            "branch_source_step_index": step.index if step else None,
            "branch_source_frame_label": frame_label,
            "branched_at": created_at,
            "prompt": prompt,
            "initial_prompt": None,
            "iteration_prompt": prompt,
            "model": settings.model,
            "resolved_model": None,
            "size": settings.size,
            "quality": settings.quality,
            "output_format": settings.outputFormat,
            "size_mode": settings.sizeMode.value,
            "width": settings.width,
            "height": settings.height,
            "output_compression": settings.outputCompression,
            "background": settings.background,
            "moderation": settings.moderation,
            "pricing_version": self.pricing.resolve(settings.model).version,
            "requested_iterations": request.iterations,
            "completed_iterations": 0,
            "created_at": created_at,
            "started_at": None,
            "completed_at": None,
            "total_latency_ms": 0,
            "estimated_cost_micro_usd": 0,
            "estimated_budget_micro_usd": request.estimatedBudgetMicroUsd,
            "stop_requested_at": None,
            "stop_reason": None,
            "stopped_at": None,
        }
        planned = [
            CreateRunPhaseRequest(name="Phase 1", prompt=prompt, requestedSteps=request.iterations)
        ]
        self.repository.insert_run_with_phases(
            run_values, phase_values(run_id, planned, 1, created_at)
        )
        self.repository.insert(
            "artifacts",
            {
                "id": copied.artifact_id,
                "run_id": run_id,
                "step_id": None,
                "kind": "source",
                "display_name": row["display_name"],
                "media_type": copied.media_type,
                "size_bytes": copied.size_bytes,
                "width": copied.width,
                "height": copied.height,
                "storage_path": copied.relative_path,
                "created_at": created_at,
            },
        )
        return self._run(run_id)

    def create_candidate_branch(self, candidate_id: str, request: CandidateBranchRequest) -> Run:
        if self.candidates is None:
            raise public_error(
                "candidate_branch_unavailable", "Candidate branching is unavailable."
            )
        candidate = self.candidates.candidate(candidate_id)
        if candidate is None or candidate.artifact is None:
            raise public_error("not_found", "The selected candidate was not found.")
        if candidate.status.value != "completed":
            raise public_error(
                "invalid_branch_source", "Only completed candidates can start a branch."
            )
        batch = self.candidates.batch(candidate.batchId)
        if batch is None:
            raise public_error("not_found", "The candidate decision metadata was not found.")
        parent = self._run(batch.runId)
        row = self.repository.artifact_row(candidate.artifact.id)
        if row is None:
            raise public_error("not_found", "The candidate image is unavailable.")

        if request.settings:
            settings = normalize_settings(request.settings)
        elif any((request.model, request.size, request.quality, request.outputFormat)):
            settings = legacy_settings(
                request.model or parent.model,
                request.size or parent.size,
                request.quality or parent.quality,
                request.outputFormat or parent.outputFormat,
            )
        else:
            settings = parent.settings

        copied = self.storage.copy_as_source(row["storage_path"], row["media_type"])
        run_id = uuid.uuid4().hex
        created_at = now_iso()
        prompt = request.prompt.strip()
        if not prompt:
            raise public_error("validation_error", "A replication prompt is required.")
        source_label = f"Candidate {candidate.ordinal} from step {batch.targetStepIndex}"
        run_values = {
            "id": run_id,
            "name": request.name.strip(),
            "status": "draft",
            "source_file_name": row["display_name"],
            "source_artifact_id": copied.artifact_id,
            "origin_type": RunOriginType.BRANCH.value,
            "lineage_id": parent.lineageId,
            "parent_run_id": parent.id,
            "branch_source_artifact_id": candidate.artifact.id,
            "branch_source_run_id_snapshot": parent.id,
            "branch_source_run_name_snapshot": parent.name,
            "branch_source_step_index": batch.targetStepIndex,
            "branch_source_frame_label": source_label,
            "candidate_batch_id_snapshot": batch.id,
            "candidate_id_snapshot": candidate.id,
            "candidate_ordinal_snapshot": candidate.ordinal,
            "candidate_source_label": source_label,
            "branched_at": created_at,
            "prompt": prompt,
            "initial_prompt": None,
            "iteration_prompt": prompt,
            "model": settings.model,
            "resolved_model": None,
            "size": settings.size,
            "quality": settings.quality,
            "output_format": settings.outputFormat,
            "size_mode": settings.sizeMode.value,
            "width": settings.width,
            "height": settings.height,
            "output_compression": settings.outputCompression,
            "background": settings.background,
            "moderation": settings.moderation,
            "pricing_version": self.pricing.resolve(settings.model).version,
            "requested_iterations": request.iterations,
            "completed_iterations": 0,
            "created_at": created_at,
            "started_at": None,
            "completed_at": None,
            "total_latency_ms": 0,
            "estimated_cost_micro_usd": 0,
            "estimated_budget_micro_usd": request.estimatedBudgetMicroUsd,
            "stop_requested_at": None,
            "stop_reason": None,
            "stopped_at": None,
        }
        planned = [
            CreateRunPhaseRequest(name="Phase 1", prompt=prompt, requestedSteps=request.iterations)
        ]
        self.repository.insert_run_with_phases(
            run_values, phase_values(run_id, planned, 1, created_at)
        )
        self.repository.insert(
            "artifacts",
            {
                "id": copied.artifact_id,
                "run_id": run_id,
                "step_id": None,
                "kind": "source",
                "display_name": row["display_name"],
                "media_type": copied.media_type,
                "size_bytes": copied.size_bytes,
                "width": copied.width,
                "height": copied.height,
                "storage_path": copied.relative_path,
                "created_at": created_at,
            },
        )
        return self._run(run_id)

    def lineage(self, lineage_id: str) -> Lineage:
        runs = self.repository.list_lineage(lineage_id)
        if not runs:
            raise public_error("not_found", "The requested lineage was not found.")
        return Lineage(id=lineage_id, runs=runs)

    def sequence(self, run_id: str, scope: str) -> SequenceProjection:
        run = self._run(run_id)
        if scope == "run":
            projection = SequenceProjection(
                scope="run", frames=self._run_frames(run), **self._metadata(run)
            )
            return projection.model_copy(
                update={"phaseBoundaries": self._phase_boundaries(projection.frames)}
            )
        if scope != "lineagePath":
            raise public_error("validation_error", "Sequence scope must be run or lineagePath.")
        projection = self._lineage_path(run, set())
        return projection.model_copy(
            update={"phaseBoundaries": self._phase_boundaries(projection.frames)}
        )

    def _lineage_path(self, run: Run, visited: set[str]) -> SequenceProjection:
        if run.id in visited:
            return SequenceProjection(
                scope="lineagePath",
                frames=self._run_frames(run),
                complete=False,
                warnings=["A lineage cycle was detected; the sequence starts at this branch."],
                **self._metadata(run),
            )
        visited.add(run.id)
        own = self._run_frames(run)
        if not run.branchSourceRunIdSnapshot:
            return SequenceProjection(scope="lineagePath", frames=own, **self._metadata(run))
        parent = self.repository.get(run.parentRunId) if run.parentRunId else None
        if parent is None:
            return SequenceProjection(
                scope="lineagePath",
                frames=own,
                complete=False,
                warnings=[
                    f"Parent run {run.branchSourceRunNameSnapshot or 'Unknown'} was deleted; "
                    "the preserved branch source is the earliest available frame."
                ],
                **self._metadata(run),
            )
        projection = self._lineage_path(parent, visited)
        source_index = None
        if run.branchSourceStepIndex is None and parent.parentRunId:
            source_index = next(
                (
                    boundary.afterFrameIndex
                    for boundary in projection.boundaries
                    if boundary.childRunId == parent.id
                ),
                None,
            )
        if source_index is None:
            source_index = next(
                (
                    index
                    for index, frame in enumerate(projection.frames)
                    if frame.artifactId == run.branchSourceArtifactId
                ),
                None,
            )
        if source_index is None:
            source_index = len(projection.frames) - 1
            projection.complete = False
            projection.warnings.append(
                "The exact branch frame is unavailable; lineage was truncated."
            )
        frames = projection.frames[: source_index + 1]
        boundary = SequenceBoundary(
            afterFrameIndex=len(frames) - 1,
            childRunId=run.id,
            childRunName=run.name,
            sourceLabel=run.branchSourceFrameLabel or "Branch source",
        )
        return SequenceProjection(
            scope="lineagePath",
            frames=[*frames, *own[1:]],
            boundaries=[
                *(item for item in projection.boundaries if item.afterFrameIndex <= source_index),
                boundary,
            ],
            complete=projection.complete,
            warnings=projection.warnings,
            **self._metadata(run),
        )

    @staticmethod
    def _metadata(run: Run) -> dict[str, object]:
        includes_source = run.sourceArtifactId is not None
        return {
            "originType": run.originType,
            "firstOperation": (
                GenerationOperation.GENERATE
                if run.originType is RunOriginType.TEXT_PROMPT
                else GenerationOperation.EDIT
            ),
            "includesSourceFrame": includes_source,
            "generatedFrameCount": sum(step.status is StepStatus.COMPLETED for step in run.steps),
            "driftBaseline": "source" if includes_source else "firstGeneratedFrame",
        }

    @staticmethod
    def _run_frames(run: Run) -> list[FrameReference]:
        frames: list[FrameReference] = []
        if run.sourceArtifact:
            source_label = "Branch source" if run.originType is RunOriginType.BRANCH else "Source"
            frames.append(LineageService._frame(run, run.sourceArtifact, None, source_label))
        by_id = {artifact.id: artifact for artifact in run.artifacts}
        for step in run.steps:
            if step.status is StepStatus.COMPLETED and step.outputArtifactId in by_id:
                frames.append(
                    LineageService._frame(
                        run, by_id[step.outputArtifactId], step.index, f"Step {step.index}"
                    )
                )
        return frames

    @staticmethod
    def _frame(run: Run, artifact, step_index: int | None, label: str) -> FrameReference:
        step = next((item for item in run.steps if item.index == step_index), None)
        batch = next(
            (item for item in run.candidateBatches if step and item.id == step.candidateBatchId),
            None,
        )
        selected = (
            next(
                (
                    candidate
                    for candidate in batch.candidates
                    if candidate.id == batch.selectedCandidateId
                ),
                None,
            )
            if batch
            else None
        )
        return FrameReference(
            artifactId=artifact.id,
            runId=run.id,
            runName=run.name,
            lineageId=run.lineageId,
            stepIndex=step_index,
            label=label,
            kind=artifact.kind,
            operation=step.operation if step else None,
            promptSnapshot=step.promptSnapshot if step else None,
            phaseId=step.phaseId if step else None,
            phaseName=step.phaseNameSnapshot if step else None,
            phaseOrdinal=step.phaseOrdinalSnapshot if step else None,
            phaseStepIndex=step.phaseStepIndex if step else None,
            phaseBoundaryBefore=bool(step and step.phaseStepIndex == 1),
            candidateBatchId=batch.id if batch else None,
            candidateId=selected.id if selected else None,
            candidateOrdinal=selected.ordinal if selected else None,
            candidateSelected=selected is not None,
            candidateCommitted=selected is not None,
            originType=run.originType,
            mediaType=artifact.mediaType,
            url=artifact.url,
            width=artifact.width,
            height=artifact.height,
            createdAt=artifact.createdAt,
        )

    @staticmethod
    def _phase_boundaries(frames: list[FrameReference]) -> list[PhaseBoundary]:
        return [
            PhaseBoundary(
                beforeFrameIndex=index,
                phaseId=frame.phaseId,
                phaseName=frame.phaseName,
                phaseOrdinal=frame.phaseOrdinal,
            )
            for index, frame in enumerate(frames)
            if frame.phaseBoundaryBefore
            and frame.phaseId is not None
            and frame.phaseName is not None
            and frame.phaseOrdinal is not None
        ]

    def _run(self, run_id: str) -> Run:
        run = self.repository.get(run_id)
        if run is None:
            raise public_error("not_found", "The requested run was not found.")
        return run
