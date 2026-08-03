from __future__ import annotations

import uuid
from sqlite3 import Row
from typing import Any

from app.domain.models import (
    Artifact,
    AttemptStatus,
    CostBasis,
    GenerationAttempt,
    GenerationOperation,
    ImageGenerationSettings,
    LineageRun,
    PhaseStatus,
    Run,
    RunOriginType,
    RunPhase,
    RunStatus,
    SizeMode,
    Step,
    StepExecutionMode,
    StepStatus,
    UsageTelemetry,
    now_iso,
)
from app.services.pricing import format_micro_usd

from .database import Database


def artifact_contract(row: Row) -> Artifact:
    artifact_id = row["id"]
    return Artifact(
        id=artifact_id,
        runId=row["run_id"],
        stepId=row["step_id"],
        kind=row["kind"],
        displayName=row["display_name"],
        mediaType=row["media_type"],
        sizeBytes=row["size_bytes"],
        width=row["width"],
        height=row["height"],
        createdAt=row["created_at"],
        url=f"/api/artifacts/{artifact_id}/content",
        downloadUrl=f"/api/artifacts/{artifact_id}/download",
    )


def attempt_contract(row: Row) -> GenerationAttempt:
    return GenerationAttempt(
        id=row["id"],
        stepId=row["step_id"],
        attemptNumber=row["attempt_number"],
        status=AttemptStatus(row["status"]),
        startedAt=row["started_at"],
        completedAt=row["completed_at"],
        latencyMs=row["latency_ms"],
        providerRequestId=row["provider_request_id"],
        providerStatusCode=row["provider_status_code"],
        errorCode=row["error_code"],
        errorMessage=row["error_message"],
        retryDelayMs=row["retry_delay_ms"],
        retryReason=row["retry_reason"],
    )


def step_contract(row: Row, attempts: list[GenerationAttempt] | None = None) -> Step:
    cost = row["estimated_cost_micro_usd"]
    return Step(
        id=row["id"],
        runId=row["run_id"],
        index=row["step_index"],
        status=StepStatus(row["status"]),
        inputArtifactId=row["input_artifact_id"],
        outputArtifactId=row["output_artifact_id"],
        operation=GenerationOperation(row["operation"]),
        executionMode=StepExecutionMode(row["execution_mode"]),
        candidateBatchId=row["candidate_batch_id"],
        settings=ImageGenerationSettings(
            model=row["model"],
            quality=row["quality"],
            sizeMode=SizeMode(row["size_mode"]),
            size=row["size"],
            width=row["width"],
            height=row["height"],
            outputFormat=row["output_format"],
            outputCompression=row["output_compression"],
            background=row["background"],
            moderation=row["moderation"],
        ),
        model=row["model"],
        resolvedModel=row["resolved_model"],
        size=row["size"],
        quality=row["quality"],
        outputFormat=row["output_format"],
        promptSnapshot=row["prompt_snapshot"],
        phaseId=row["phase_id"],
        phaseStepIndex=row["phase_step_index"],
        phaseNameSnapshot=row["phase_name_snapshot"],
        phaseOrdinalSnapshot=row["phase_ordinal_snapshot"],
        latencyMs=row["latency_ms"],
        retryCount=row["retry_count"],
        errorCode=row["error_code"],
        errorMessage=row["error_message"],
        providerRequestId=row["provider_request_id"],
        usage=UsageTelemetry(
            inputTextTokens=row["input_text_tokens"],
            cachedInputTextTokens=row["cached_input_text_tokens"],
            inputImageTokens=row["input_image_tokens"],
            cachedInputImageTokens=row["cached_input_image_tokens"],
            outputImageTokens=row["output_image_tokens"],
            totalTokens=row["total_tokens"],
        ),
        estimatedCostMicroUsd=cost,
        estimatedCostUsd=format_micro_usd(cost),
        costBasis=CostBasis(row["cost_basis"]) if row["cost_basis"] else None,
        pricingVersion=row["pricing_version"],
        costComplete=bool(row["cost_complete"]),
        attempts=attempts or [],
        createdAt=row["created_at"],
        startedAt=row["started_at"],
        completedAt=row["completed_at"],
    )


def phase_contract(row: Row, stats: Row | None = None) -> RunPhase:
    observed = int(stats["observed_cost"] or 0) if stats else 0
    return RunPhase(
        id=row["id"],
        runId=row["run_id"],
        ordinal=row["ordinal"],
        name=row["name"],
        prompt=row["prompt"],
        requestedSteps=row["requested_steps"],
        startStepIndex=row["start_step_index"],
        endStepIndex=row["end_step_index"],
        completedSteps=row["completed_steps"],
        status=PhaseStatus(row["status"]),
        revision=row["revision"],
        observedCostMicroUsd=observed,
        observedCostUsd=format_micro_usd(observed) or "0.000000",
        attempts=int(stats["attempts"] or 0) if stats else 0,
        retries=int(stats["retries"] or 0) if stats else 0,
        generationLatencyMs=int(stats["latency"] or 0) if stats else 0,
        createdAt=row["created_at"],
        startedAt=row["started_at"],
        completedAt=row["completed_at"],
    )


class RunRepository:
    def __init__(self, database: Database) -> None:
        self.db = database

    def insert(self, table: str, values: dict[str, Any]) -> None:
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        self.db.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(values.values())
        )

    def insert_run_with_phases(self, values: dict[str, Any], phases: list[dict[str, Any]]) -> None:
        with self.db.connect() as connection:
            columns = ", ".join(values)
            placeholders = ", ".join("?" for _ in values)
            connection.execute(
                f"INSERT INTO runs ({columns}) VALUES ({placeholders})", tuple(values.values())
            )
            for phase in phases:
                phase_columns = ", ".join(phase)
                phase_placeholders = ", ".join("?" for _ in phase)
                connection.execute(
                    f"INSERT INTO run_phases ({phase_columns}) VALUES ({phase_placeholders})",
                    tuple(phase.values()),
                )

    def update(self, table: str, identifier: str, values: dict[str, Any]) -> None:
        assignments = ", ".join(f"{key} = ?" for key in values)
        self.db.execute(
            f"UPDATE {table} SET {assignments} WHERE id = ?", (*values.values(), identifier)
        )

    def transition(
        self,
        table: str,
        identifier: str,
        expected: set[str],
        status: str,
        values: dict[str, Any] | None = None,
    ) -> bool:
        updates = {"status": status, **(values or {})}
        assignments = ", ".join(f"{key} = ?" for key in updates)
        placeholders = ", ".join("?" for _ in expected)
        count = self.db.execute_rowcount(
            f"UPDATE {table} SET {assignments} WHERE id = ? AND status IN ({placeholders})",
            (*updates.values(), identifier, *sorted(expected)),
        )
        return count == 1

    def get(self, run_id: str) -> Run | None:
        row = self.db.query_one("SELECT * FROM runs WHERE id = ?", (run_id,))
        if row is None:
            return None
        artifacts = [
            artifact_contract(item)
            for item in self.db.query_all(
                "SELECT * FROM artifacts WHERE run_id = ? ORDER BY created_at", (run_id,)
            )
        ]
        step_rows = self.db.query_all(
            "SELECT * FROM steps WHERE run_id = ? ORDER BY step_index", (run_id,)
        )
        attempts_by_step: dict[str, list[GenerationAttempt]] = {}
        for attempt_row in self.db.query_all(
            """SELECT generation_attempts.* FROM generation_attempts
            JOIN steps ON steps.id = generation_attempts.step_id
            WHERE steps.run_id = ? ORDER BY steps.step_index, attempt_number""",
            (run_id,),
        ):
            attempt = attempt_contract(attempt_row)
            attempts_by_step.setdefault(attempt.stepId, []).append(attempt)
        steps = [step_contract(item, attempts_by_step.get(item["id"], [])) for item in step_rows]
        source = next((item for item in artifacts if item.id == row["source_artifact_id"]), None)
        phases = self.phases(run_id)
        return Run(
            id=row["id"],
            name=row["name"],
            status=RunStatus(row["status"]),
            sourceFileName=row["source_file_name"],
            sourceArtifactId=row["source_artifact_id"],
            originType=RunOriginType(row["origin_type"]),
            lineageId=row["lineage_id"],
            parentRunId=row["parent_run_id"],
            branchSourceArtifactId=row["branch_source_artifact_id"],
            branchSourceRunIdSnapshot=row["branch_source_run_id_snapshot"],
            branchSourceRunNameSnapshot=row["branch_source_run_name_snapshot"],
            branchSourceStepIndex=row["branch_source_step_index"],
            branchSourceFrameLabel=row["branch_source_frame_label"],
            candidateBatchIdSnapshot=row["candidate_batch_id_snapshot"],
            candidateIdSnapshot=row["candidate_id_snapshot"],
            candidateOrdinalSnapshot=row["candidate_ordinal_snapshot"],
            candidateSourceLabel=row["candidate_source_label"],
            branchedAt=row["branched_at"],
            prompt=row["prompt"],
            initialPrompt=row["initial_prompt"],
            iterationPrompt=row["iteration_prompt"],
            settings=ImageGenerationSettings(
                model=row["model"],
                quality=row["quality"],
                sizeMode=SizeMode(row["size_mode"]),
                size=row["size"],
                width=row["width"],
                height=row["height"],
                outputFormat=row["output_format"],
                outputCompression=row["output_compression"],
                background=row["background"],
                moderation=row["moderation"],
            ),
            model=row["model"],
            resolvedModel=row["resolved_model"],
            size=row["size"],
            quality=row["quality"],
            outputFormat=row["output_format"],
            pricingVersion=row["pricing_version"],
            requestedIterations=row["requested_iterations"],
            completedIterations=row["completed_iterations"],
            createdAt=row["created_at"],
            startedAt=row["started_at"],
            completedAt=row["completed_at"],
            totalLatencyMs=row["total_latency_ms"],
            estimatedCostMicroUsd=row["estimated_cost_micro_usd"],
            estimatedCostUsd=format_micro_usd(row["estimated_cost_micro_usd"]) or "0.000000",
            estimatedBudgetMicroUsd=row["estimated_budget_micro_usd"],
            estimatedBudgetUsd=format_micro_usd(row["estimated_budget_micro_usd"]),
            stopRequestedAt=row["stop_requested_at"],
            stopReason=row["stop_reason"],
            stoppedAt=row["stopped_at"],
            sourceArtifact=source,
            phases=phases,
            steps=steps,
            artifacts=artifacts,
            candidateBatches=self._candidate_batches(run_id),
        )

    def _candidate_batches(self, run_id: str):
        from .candidates import CandidateRepository

        return CandidateRepository(self.db).list_for_run(run_id)

    def phases(self, run_id: str) -> list[RunPhase]:
        result: list[RunPhase] = []
        for row in self.db.query_all(
            "SELECT * FROM run_phases WHERE run_id = ? ORDER BY ordinal", (run_id,)
        ):
            stats = self.db.query_one(
                """SELECT COALESCE(SUM(estimated_cost_micro_usd), 0) AS observed_cost,
                (SELECT COUNT(*) FROM generation_attempts
                 JOIN steps attempt_steps ON attempt_steps.id = generation_attempts.step_id
                 WHERE attempt_steps.phase_id = ?) AS attempts,
                COALESCE(SUM(steps.retry_count), 0) AS retries,
                COALESCE(SUM(steps.latency_ms), 0) AS latency
                FROM steps WHERE steps.phase_id = ?""",
                (row["id"], row["id"]),
            )
            result.append(phase_contract(row, stats))
        return result

    def phase(self, run_id: str, phase_id: str) -> RunPhase | None:
        return next((item for item in self.phases(run_id) if item.id == phase_id), None)

    def phase_for_step(self, run_id: str, step_index: int) -> RunPhase | None:
        row = self.db.query_one(
            """SELECT * FROM run_phases WHERE run_id = ?
            AND start_step_index <= ? AND end_step_index >= ? LIMIT 1""",
            (run_id, step_index, step_index),
        )
        return phase_contract(row) if row else None

    def append_phase(
        self,
        run_id: str,
        name: str,
        prompt: str,
        requested_steps: int,
        prompt_improvement_id: str | None = None,
        budget: int | None = None,
    ) -> RunPhase | None:
        identifier = uuid.uuid4().hex
        created_at = now_iso()
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            run = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if run is None:
                return None
            latest = connection.execute(
                """SELECT COALESCE(MAX(ordinal), 0) AS ordinal,
                MAX(end_step_index) AS end_index FROM run_phases WHERE run_id = ?""",
                (run_id,),
            ).fetchone()
            offset = 1 if run["origin_type"] == "textPrompt" else 0
            start = int(latest["end_index"] or offset) + 1
            total = start + requested_steps - 1
            if total > 50:
                raise ValueError("operation_limit")
            ordinal = int(latest["ordinal"]) + 1
            connection.execute(
                """INSERT INTO run_phases
                (id, run_id, ordinal, name, prompt, requested_steps, start_step_index,
                 end_step_index, completed_steps, status, revision, prompt_improvement_id,
                 created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'planned', 1, ?, ?)""",
                (
                    identifier,
                    run_id,
                    ordinal,
                    name,
                    prompt,
                    requested_steps,
                    start,
                    total,
                    prompt_improvement_id,
                    created_at,
                ),
            )
            connection.execute(
                """UPDATE runs SET requested_iterations = ?, iteration_prompt = ?, prompt = ?,
                estimated_budget_micro_usd = COALESCE(?, estimated_budget_micro_usd)
                WHERE id = ?""",
                (total, prompt, prompt, budget, run_id),
            )
        result = self.phase(run_id, identifier)
        assert result is not None
        return result

    def update_planned_phase(
        self,
        run_id: str,
        phase_id: str,
        expected_revision: int,
        name: str | None,
        prompt: str | None,
        requested_steps: int | None,
        prompt_improvement_id: str | None,
    ) -> str:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            phase = connection.execute(
                "SELECT * FROM run_phases WHERE id = ? AND run_id = ?", (phase_id, run_id)
            ).fetchone()
            if phase is None:
                return "missing"
            if phase["status"] != "planned":
                return "immutable"
            if phase["revision"] != expected_revision:
                return "conflict"
            steps = requested_steps or phase["requested_steps"]
            delta = steps - phase["requested_steps"]
            maximum = connection.execute(
                "SELECT COALESCE(MAX(end_step_index), 0) FROM run_phases WHERE run_id = ?",
                (run_id,),
            ).fetchone()[0]
            if maximum + delta > 50:
                return "limit"
            connection.execute(
                """UPDATE run_phases SET name = ?, prompt = ?, requested_steps = ?,
                end_step_index = end_step_index + ?, revision = revision + 1,
                prompt_improvement_id = COALESCE(?, prompt_improvement_id)
                WHERE id = ? AND status = 'planned' AND revision = ?""",
                (
                    name or phase["name"],
                    prompt or phase["prompt"],
                    steps,
                    delta,
                    prompt_improvement_id,
                    phase_id,
                    expected_revision,
                ),
            )
            if delta:
                connection.execute(
                    """UPDATE run_phases SET start_step_index = start_step_index + ?,
                    end_step_index = end_step_index + ?, revision = revision + 1
                    WHERE run_id = ? AND ordinal > ?""",
                    (delta, delta, run_id, phase["ordinal"]),
                )
            latest_prompt = prompt or phase["prompt"]
            connection.execute(
                """UPDATE runs SET requested_iterations = requested_iterations + ?,
                iteration_prompt = ?, prompt = ? WHERE id = ?""",
                (delta, latest_prompt, latest_prompt, run_id),
            )
        return "updated"

    def delete_planned_phase(self, run_id: str, phase_id: str) -> str:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            phase = connection.execute(
                "SELECT * FROM run_phases WHERE id = ? AND run_id = ?", (phase_id, run_id)
            ).fetchone()
            if phase is None:
                return "missing"
            if phase["status"] != "planned":
                return "immutable"
            if connection.execute("SELECT 1 FROM steps WHERE phase_id = ?", (phase_id,)).fetchone():
                return "immutable"
            connection.execute("DELETE FROM run_phases WHERE id = ?", (phase_id,))
            connection.execute(
                """UPDATE run_phases SET ordinal = ordinal - 1,
                start_step_index = start_step_index - ?, end_step_index = end_step_index - ?,
                revision = revision + 1 WHERE run_id = ? AND ordinal > ?""",
                (
                    phase["requested_steps"],
                    phase["requested_steps"],
                    run_id,
                    phase["ordinal"],
                ),
            )
            connection.execute(
                "UPDATE runs SET requested_iterations = requested_iterations - ? WHERE id = ?",
                (phase["requested_steps"], run_id),
            )
        return "deleted"

    def set_phase_status(self, phase_id: str, status: PhaseStatus, **values: Any) -> bool:
        updates = {"status": status.value, "revision": self._phase_revision(phase_id) + 1, **values}
        assignments = ", ".join(f"{key} = ?" for key in updates)
        return (
            self.db.execute_rowcount(
                f"UPDATE run_phases SET {assignments} WHERE id = ?", (*updates.values(), phase_id)
            )
            == 1
        )

    def _phase_revision(self, phase_id: str) -> int:
        row = self.db.query_one("SELECT revision FROM run_phases WHERE id = ?", (phase_id,))
        return int(row["revision"]) if row else 0

    def complete_phase_step(self, phase_id: str) -> None:
        completed_at = now_iso()
        self.db.execute(
            """UPDATE run_phases SET completed_steps = completed_steps + 1,
            status = CASE WHEN completed_steps + 1 >= requested_steps
                THEN 'completed' ELSE 'active' END,
            completed_at = CASE WHEN completed_steps + 1 >= requested_steps THEN ? ELSE NULL END,
            revision = revision + 1 WHERE id = ?""",
            (completed_at, phase_id),
        )

    def list(self) -> list[Run]:
        return [
            run
            for row in self.db.query_all("SELECT id FROM runs ORDER BY created_at DESC")
            if (run := self.get(row["id"]))
        ]

    def artifact_path(self, artifact_id: str) -> tuple[Artifact, str] | None:
        row = self.db.query_one("SELECT * FROM artifacts WHERE id = ?", (artifact_id,))
        return (artifact_contract(row), row["storage_path"]) if row else None

    def artifact_row(self, artifact_id: str) -> Row | None:
        return self.db.query_one("SELECT * FROM artifacts WHERE id = ?", (artifact_id,))

    def list_lineage(self, lineage_id: str) -> list[LineageRun]:
        return [
            LineageRun(
                id=row["id"],
                name=row["name"],
                status=RunStatus(row["status"]),
                lineageId=row["lineage_id"],
                parentRunId=row["parent_run_id"],
                branchSourceStepIndex=row["branch_source_step_index"],
                branchSourceFrameLabel=row["branch_source_frame_label"],
                branchSourceRunNameSnapshot=row["branch_source_run_name_snapshot"],
                createdAt=row["created_at"],
                completedIterations=row["completed_iterations"],
                requestedIterations=row["requested_iterations"],
                originType=RunOriginType(row["origin_type"]),
                initialPrompt=row["initial_prompt"],
                iterationPrompt=row["iteration_prompt"],
            )
            for row in self.db.query_all(
                "SELECT * FROM runs WHERE lineage_id = ? ORDER BY created_at, id", (lineage_id,)
            )
        ]

    def artifact_paths_for_run(self, run_id: str) -> list[str]:
        return [
            row["storage_path"]
            for row in self.db.query_all(
                "SELECT storage_path FROM artifacts WHERE run_id = ?", (run_id,)
            )
        ]

    def active_exports_reference_run(self, run_id: str) -> bool:
        row = self.db.query_one(
            """SELECT 1 FROM export_frames JOIN exports ON exports.id = export_frames.export_id
            WHERE export_frames.run_id_snapshot = ? AND exports.status IN ('queued', 'running')
            LIMIT 1""",
            (run_id,),
        )
        return row is not None

    def next_step_index(self, run_id: str) -> int:
        row = self.db.query_one(
            "SELECT COALESCE(MAX(step_index), 0) + 1 AS next_index FROM steps WHERE run_id = ?",
            (run_id,),
        )
        return int(row["next_index"]) if row else 1

    def next_attempt_number(self, step_id: str) -> int:
        row = self.db.query_one(
            """SELECT COALESCE(MAX(attempt_number), 0) + 1 AS next_attempt
            FROM generation_attempts WHERE step_id = ?""",
            (step_id,),
        )
        return int(row["next_attempt"]) if row else 1

    def step_row(self, run_id: str, step_index: int) -> Row | None:
        return self.db.query_one(
            "SELECT * FROM steps WHERE run_id = ? AND step_index = ?",
            (run_id, step_index),
        )

    def attempt_row(self, step_id: str, attempt_number: int) -> Row | None:
        return self.db.query_one(
            "SELECT * FROM generation_attempts WHERE step_id = ? AND attempt_number = ?",
            (step_id, attempt_number),
        )

    def request_stop(self, run_id: str, requested_at: str, reason: str) -> str | None:
        with self.db.connect() as connection:
            row = connection.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            status = row["status"]
            if status == RunStatus.QUEUED.value:
                connection.execute(
                    """UPDATE runs SET status = 'canceled', stop_requested_at = ?,
                    stop_reason = ?, stopped_at = ?, completed_at = ? WHERE id = ?""",
                    (requested_at, reason, requested_at, requested_at, run_id),
                )
                return RunStatus.CANCELED.value
            if status == RunStatus.RUNNING.value:
                connection.execute(
                    """UPDATE runs SET stop_requested_at = COALESCE(stop_requested_at, ?),
                    stop_reason = COALESCE(stop_reason, ?) WHERE id = ?""",
                    (requested_at, reason, run_id),
                )
                return RunStatus.RUNNING.value
            return status

    def reset_failed_step(self, run_id: str, step_index: int) -> int | None:
        with self.db.connect() as connection:
            run = connection.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
            step = connection.execute(
                "SELECT id, status, phase_id FROM steps WHERE run_id = ? AND step_index = ?",
                (run_id, step_index),
            ).fetchone()
            if run is None or step is None:
                return None
            if run["status"] in {RunStatus.QUEUED.value, RunStatus.RUNNING.value}:
                return -1
            if step["status"] != StepStatus.FAILED.value:
                return -2
            next_attempt = connection.execute(
                """SELECT COALESCE(MAX(attempt_number), 0) + 1
                FROM generation_attempts WHERE step_id = ?""",
                (step["id"],),
            ).fetchone()[0]
            connection.execute(
                """UPDATE steps SET status = 'queued', output_artifact_id = NULL,
                latency_ms = NULL, error_code = NULL, error_message = NULL,
                started_at = NULL, completed_at = NULL WHERE id = ? AND status = 'failed'""",
                (step["id"],),
            )
            connection.execute(
                """UPDATE runs SET status = 'queued', completed_at = NULL,
                stop_requested_at = NULL, stop_reason = NULL, stopped_at = NULL
                WHERE id = ?""",
                (run_id,),
            )
            if step["phase_id"]:
                connection.execute(
                    """UPDATE run_phases SET status = 'active', completed_at = NULL,
                    revision = revision + 1 WHERE id = ?""",
                    (step["phase_id"],),
                )
            return int(next_attempt)

    def delete(self, run_id: str) -> bool:
        with self.db.connect() as connection:
            exists = connection.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone()
            if exists is None:
                return False
            artifact_ids = [
                row[0]
                for row in connection.execute(
                    "SELECT id FROM artifacts WHERE run_id = ?", (run_id,)
                ).fetchall()
            ]
            if artifact_ids:
                placeholders = ",".join("?" for _ in artifact_ids)
                connection.execute(
                    f"DELETE FROM comparisons WHERE artifact_a_id IN ({placeholders}) "
                    f"OR artifact_b_id IN ({placeholders})",
                    (*artifact_ids, *artifact_ids),
                )
            connection.execute("DELETE FROM local_jobs WHERE run_id = ?", (run_id,))
            connection.execute(
                "UPDATE runs SET parent_run_id = NULL WHERE parent_run_id = ?", (run_id,)
            )
            connection.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            return True

    def recover_interrupted(self) -> int:
        interrupted_at = now_iso()
        self.db.execute(
            """UPDATE generation_attempts SET status = 'failed', error_code = 'interrupted',
            error_message = 'Provider attempt was interrupted by an application restart.',
            completed_at = ? WHERE status IN ('running', 'retrying')""",
            (interrupted_at,),
        )
        self.db.execute(
            """UPDATE run_phases SET status = CASE
            WHEN status = 'active' THEN 'paused' ELSE status END,
            revision = revision + CASE WHEN status = 'active' THEN 1 ELSE 0 END
            WHERE status = 'active'""",
            (),
        )
        self.db.execute(
            """UPDATE steps SET status = 'failed', error_code = 'interrupted',
            error_message = 'Generation was interrupted by an application restart.',
            completed_at = ? WHERE status IN ('queued', 'running')""",
            (interrupted_at,),
        )
        self.db.execute(
            """UPDATE runs SET status = 'canceled', stopped_at = ?, completed_at = ?
            WHERE status IN ('queued', 'running') AND stop_requested_at IS NOT NULL""",
            (interrupted_at, interrupted_at),
        )
        return self.db.execute_rowcount(
            """UPDATE runs SET status = 'failed', completed_at = ?
            WHERE status IN ('queued', 'running') AND stop_requested_at IS NULL""",
            (interrupted_at,),
        )

    def recover_local_jobs(self) -> int:
        interrupted_at = now_iso()
        return self.db.execute_rowcount(
            """UPDATE local_jobs SET status = 'failed', stage = 'failed', completed_at = ?,
            error_message = 'Local analysis was interrupted by an application restart.'
            WHERE kind = 'driftAnalysis' AND status IN ('queued', 'running')""",
            (interrupted_at,),
        )
