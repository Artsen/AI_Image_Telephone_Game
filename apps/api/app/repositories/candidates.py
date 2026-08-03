from __future__ import annotations

import json
from sqlite3 import Row
from typing import Any

from app.domain.models import (
    AttemptStatus,
    Candidate,
    CandidateAttempt,
    CandidateBatch,
    CandidateBatchStatus,
    CandidateStatus,
    CostBasis,
    GenerationOperation,
    ImageGenerationSettings,
    RunStatus,
    UsageTelemetry,
    now_iso,
)
from app.services.pricing import format_micro_usd

from .database import Database
from .runs import artifact_contract

ACTIVE_BATCH_STATUSES = ("queued", "running", "awaitingSelection")


def attempt_contract(row: Row) -> CandidateAttempt:
    return CandidateAttempt(
        id=row["id"],
        candidateId=row["candidate_id"],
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


class CandidateRepository:
    def __init__(self, database: Database) -> None:
        self.db = database

    def candidate(self, candidate_id: str) -> Candidate | None:
        row = self.db.query_one("SELECT * FROM candidates WHERE id = ?", (candidate_id,))
        return self._candidate_contract(row) if row else None

    def batch(self, batch_id: str) -> CandidateBatch | None:
        row = self.db.query_one("SELECT * FROM candidate_batches WHERE id = ?", (batch_id,))
        return self._batch_contract(row) if row else None

    def list_for_run(self, run_id: str) -> list[CandidateBatch]:
        return [
            self._batch_contract(row)
            for row in self.db.query_all(
                "SELECT * FROM candidate_batches WHERE run_id = ? ORDER BY created_at DESC",
                (run_id,),
            )
        ]

    def active_for_run(self, run_id: str) -> CandidateBatch | None:
        row = self.db.query_one(
            """SELECT * FROM candidate_batches WHERE run_id = ?
            AND status IN ('queued', 'running', 'awaitingSelection')
            ORDER BY created_at DESC LIMIT 1""",
            (run_id,),
        )
        return self._batch_contract(row) if row else None

    def create_decision(
        self,
        run_id: str,
        phase_values: dict[str, Any] | None,
        step_values: dict[str, Any],
        batch_values: dict[str, Any],
        candidates: list[dict[str, Any]],
        run_updates: dict[str, Any],
    ) -> None:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            run = connection.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
            if run is None:
                raise ValueError("missing_run")
            active = connection.execute(
                """SELECT 1 FROM candidate_batches WHERE run_id = ?
                AND status IN ('queued', 'running', 'awaitingSelection')""",
                (run_id,),
            ).fetchone()
            if active:
                raise ValueError("active_batch")
            if phase_values:
                self._insert(connection, "run_phases", phase_values)
            self._insert(connection, "steps", step_values)
            self._insert(connection, "candidate_batches", batch_values)
            for values in candidates:
                self._insert(connection, "candidates", values)
            connection.execute(
                "UPDATE steps SET candidate_batch_id = ? WHERE id = ?",
                (batch_values["id"], step_values["id"]),
            )
            self._update(connection, "runs", run_id, run_updates)

    def update_batch(self, batch_id: str, values: dict[str, Any]) -> None:
        self._update_direct("candidate_batches", batch_id, values)

    def update_candidate(self, candidate_id: str, values: dict[str, Any]) -> None:
        self._update_direct("candidates", candidate_id, values)

    def insert_attempt(self, values: dict[str, Any]) -> None:
        with self.db.connect() as connection:
            self._insert(connection, "candidate_attempts", values)

    def update_attempt(self, attempt_id: str, values: dict[str, Any]) -> None:
        self._update_direct("candidate_attempts", attempt_id, values)

    def attempt_row(self, candidate_id: str, attempt_number: int) -> Row | None:
        return self.db.query_one(
            """SELECT * FROM candidate_attempts
            WHERE candidate_id = ? AND attempt_number = ?""",
            (candidate_id, attempt_number),
        )

    def next_attempt_number(self, candidate_id: str) -> int:
        row = self.db.query_one(
            """SELECT COALESCE(MAX(attempt_number), 0) + 1 AS value
            FROM candidate_attempts WHERE candidate_id = ?""",
            (candidate_id,),
        )
        return int(row["value"]) if row else 1

    def refresh_counts(self, batch_id: str) -> tuple[int, int, int]:
        row = self.db.query_one(
            """SELECT
            SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed,
            SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
            COALESCE(SUM(estimated_cost_micro_usd), 0) AS cost
            FROM candidates WHERE batch_id = ?""",
            (batch_id,),
        )
        completed = int(row["completed"] or 0) if row else 0
        failed = int(row["failed"] or 0) if row else 0
        cost = int(row["cost"] or 0) if row else 0
        self.update_batch(
            batch_id,
            {
                "completed_candidates": completed,
                "failed_candidates": failed,
                "observed_cost_micro_usd": cost,
            },
        )
        return completed, failed, cost

    def request_cancel(self, batch_id: str) -> bool:
        return (
            self.db.execute_rowcount(
                """UPDATE candidate_batches
                SET cancel_requested_at = COALESCE(cancel_requested_at, ?)
                WHERE id = ? AND status IN ('queued', 'running')""",
                (now_iso(), batch_id),
            )
            == 1
        )

    def reset_for_retry(self, batch_id: str) -> int:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            batch = connection.execute(
                """SELECT run_id, phase_id, target_step_id, status
                FROM candidate_batches WHERE id = ?""",
                (batch_id,),
            ).fetchone()
            if batch is None or batch["status"] not in {"awaitingSelection", "failed", "canceled"}:
                return -1
            cursor = connection.execute(
                """UPDATE candidates SET status = 'queued', error_code = NULL,
                error_message = NULL, started_at = NULL, completed_at = NULL
                WHERE batch_id = ? AND status IN ('failed', 'canceled')""",
                (batch_id,),
            )
            if cursor.rowcount < 1:
                return 0
            connection.execute(
                """UPDATE candidate_batches SET status = 'queued', cancel_requested_at = NULL,
                completed_at = NULL, error_code = NULL, error_message = NULL WHERE id = ?""",
                (batch_id,),
            )
            connection.execute(
                """
                UPDATE steps
                SET status = 'queued', error_code = NULL, error_message = NULL
                WHERE id = ?
                """,
                (batch["target_step_id"],),
            )
            connection.execute(
                """UPDATE runs SET status = 'queued', completed_at = NULL,
                stop_requested_at = NULL, stop_reason = NULL, stopped_at = NULL WHERE id = ?""",
                (batch["run_id"],),
            )
            connection.execute(
                """UPDATE run_phases SET status = 'active', completed_at = NULL,
                revision = revision + 1 WHERE id = ?""",
                (batch["phase_id"],),
            )
            return cursor.rowcount

    def cancel_unstarted(self, batch_id: str, message: str) -> int:
        return self.db.execute_rowcount(
            """UPDATE candidates SET status = 'canceled', error_code = 'candidate_canceled',
            error_message = ?, completed_at = ? WHERE batch_id = ? AND status = 'queued'""",
            (message, now_iso(), batch_id),
        )

    def select(self, batch_id: str, candidate_id: str) -> tuple[bool, str] | None:
        selected_at = now_iso()
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            batch = connection.execute(
                "SELECT * FROM candidate_batches WHERE id = ?", (batch_id,)
            ).fetchone()
            candidate = connection.execute(
                "SELECT * FROM candidates WHERE id = ?", (candidate_id,)
            ).fetchone()
            if batch is None or candidate is None:
                return None
            if batch["status"] != CandidateBatchStatus.AWAITING_SELECTION.value:
                return False, "resolved"
            if candidate["batch_id"] != batch_id:
                return False, "wrong_batch"
            if (
                candidate["status"] != CandidateStatus.COMPLETED.value
                or not candidate["artifact_id"]
            ):
                return False, "candidate_unavailable"
            step = connection.execute(
                "SELECT * FROM steps WHERE id = ?", (batch["target_step_id"],)
            ).fetchone()
            run = connection.execute(
                "SELECT * FROM runs WHERE id = ?", (batch["run_id"],)
            ).fetchone()
            if step is None or run is None or step["status"] != "awaitingSelection":
                return False, "step_conflict"
            latency = connection.execute(
                "SELECT COALESCE(SUM(latency_ms), 0) FROM candidates WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()[0]
            connection.execute(
                "UPDATE candidates SET selected_at = ? WHERE id = ?", (selected_at, candidate_id)
            )
            connection.execute(
                """UPDATE candidate_batches SET status = 'resolved', selected_candidate_id = ?,
                resolved_at = ?, completed_at = ? WHERE id = ?""",
                (candidate_id, selected_at, selected_at, batch_id),
            )
            connection.execute(
                "UPDATE artifacts SET kind = 'generated', step_id = ? WHERE id = ?",
                (step["id"], candidate["artifact_id"]),
            )
            connection.execute(
                """UPDATE steps SET status = 'completed', output_artifact_id = ?, latency_ms = ?,
                retry_count = ?, resolved_model = ?, provider_request_id = ?,
                estimated_cost_micro_usd = ?, cost_basis = 'candidateSet', pricing_version = ?,
                cost_complete = ?, completed_at = ? WHERE id = ?""",
                (
                    candidate["artifact_id"],
                    latency,
                    sum(
                        row[0]
                        for row in connection.execute(
                            "SELECT retry_count FROM candidates WHERE batch_id = ?", (batch_id,)
                        ).fetchall()
                    ),
                    candidate["resolved_model"],
                    candidate["provider_request_id"],
                    batch["observed_cost_micro_usd"],
                    batch["pricing_version"],
                    int(
                        all(
                            bool(row[0])
                            for row in connection.execute(
                                "SELECT cost_complete FROM candidates WHERE batch_id = ?",
                                (batch_id,),
                            ).fetchall()
                            if row is not None
                        )
                    ),
                    selected_at,
                    step["id"],
                ),
            )
            connection.execute(
                """UPDATE run_phases SET completed_steps = completed_steps + 1,
                status = CASE WHEN completed_steps + 1 >= requested_steps
                    THEN 'completed' ELSE 'active' END,
                completed_at = CASE WHEN completed_steps + 1 >= requested_steps
                    THEN ? ELSE NULL END,
                revision = revision + 1 WHERE id = ?""",
                (selected_at, batch["phase_id"]),
            )
            completed = int(run["completed_iterations"]) + 1
            more_work = completed < int(run["requested_iterations"])
            target_status = RunStatus.QUEUED.value if more_work else RunStatus.COMPLETED.value
            connection.execute(
                """UPDATE runs SET status = ?, completed_iterations = ?,
                total_latency_ms = COALESCE(total_latency_ms, 0) + ?, resolved_model = ?,
                completed_at = ?, stop_requested_at = NULL, stop_reason = NULL, stopped_at = NULL
                WHERE id = ?""",
                (
                    target_status,
                    completed,
                    latency,
                    candidate["resolved_model"] or run["resolved_model"],
                    None if more_work else selected_at,
                    batch["run_id"],
                ),
            )
            return more_work, "selected"

    def recover_interrupted(self) -> int:
        recovered_at = now_iso()
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """UPDATE candidate_attempts SET status = 'failed', error_code = 'interrupted',
                error_message = 'Candidate request was interrupted by an application restart.',
                completed_at = ? WHERE status IN ('running', 'retrying')""",
                (recovered_at,),
            )
            connection.execute(
                """UPDATE candidates SET status = 'failed', error_code = 'interrupted',
                error_message = 'Candidate generation was interrupted by an application restart.',
                completed_at = ? WHERE status IN ('queued', 'running')""",
                (recovered_at,),
            )
            rows = connection.execute(
                """SELECT id, run_id, phase_id, target_step_id FROM candidate_batches
                WHERE status IN ('queued', 'running')"""
            ).fetchall()
            for row in rows:
                completed = connection.execute(
                    "SELECT COUNT(*) FROM candidates WHERE batch_id = ? AND status = 'completed'",
                    (row["id"],),
                ).fetchone()[0]
                status = "awaitingSelection" if completed else "failed"
                connection.execute(
                    """UPDATE candidate_batches SET status = ?, ready_at = ?, completed_at = ?,
                    error_code = 'interrupted', error_message = ? WHERE id = ?""",
                    (
                        status,
                        recovered_at if completed else None,
                        recovered_at,
                        "Candidate generation was interrupted; paid work was not restarted.",
                        row["id"],
                    ),
                )
                connection.execute(
                    "UPDATE steps SET status = ?, error_code = ? WHERE id = ?",
                    (status, None if completed else "interrupted", row["target_step_id"]),
                )
                connection.execute(
                    "UPDATE runs SET status = ?, completed_at = ? WHERE id = ?",
                    (status, None if completed else recovered_at, row["run_id"]),
                )
                connection.execute(
                    "UPDATE run_phases SET status = ? WHERE id = ?",
                    ("active" if completed else "failed", row["phase_id"]),
                )
            return len(rows)

    def _candidate_contract(self, row: Row) -> Candidate:
        artifact_row = (
            self.db.query_one("SELECT * FROM artifacts WHERE id = ?", (row["artifact_id"],))
            if row["artifact_id"]
            else None
        )
        attempts = [
            attempt_contract(item)
            for item in self.db.query_all(
                "SELECT * FROM candidate_attempts WHERE candidate_id = ? ORDER BY attempt_number",
                (row["id"],),
            )
        ]
        branches = self.db.query_one(
            "SELECT COUNT(*) AS value FROM runs WHERE candidate_id_snapshot = ?", (row["id"],)
        )
        cost = row["estimated_cost_micro_usd"]
        return Candidate(
            id=row["id"],
            batchId=row["batch_id"],
            ordinal=row["ordinal"],
            status=CandidateStatus(row["status"]),
            artifactId=row["artifact_id"],
            artifact=artifact_contract(artifact_row) if artifact_row else None,
            latencyMs=row["latency_ms"],
            retryCount=row["retry_count"],
            providerRequestId=row["provider_request_id"],
            resolvedModel=row["resolved_model"],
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
            errorCode=row["error_code"],
            errorMessage=row["error_message"],
            attempts=attempts,
            branchCount=int(branches["value"] if branches else 0),
            createdAt=row["created_at"],
            startedAt=row["started_at"],
            completedAt=row["completed_at"],
            selectedAt=row["selected_at"],
        )

    def _batch_contract(self, row: Row) -> CandidateBatch:
        settings_data = json.loads(row["settings_json"])
        settings = ImageGenerationSettings.model_validate(settings_data)
        candidates = [
            self._candidate_contract(item)
            for item in self.db.query_all(
                "SELECT * FROM candidates WHERE batch_id = ? ORDER BY ordinal", (row["id"],)
            )
        ]
        estimated = row["estimated_cost_micro_usd"]
        observed = row["observed_cost_micro_usd"]
        return CandidateBatch(
            id=row["id"],
            runId=row["run_id"],
            phaseId=row["phase_id"],
            targetStepId=row["target_step_id"],
            targetStepIndex=row["target_step_index"],
            phaseStepIndex=row["phase_step_index"],
            sourceArtifactId=row["source_artifact_id"],
            sourceRunNameSnapshot=row["source_run_name_snapshot"],
            sourceFrameLabel=row["source_frame_label"],
            sourceWidth=row["source_width"],
            sourceHeight=row["source_height"],
            sourceMediaType=row["source_media_type"],
            lineageIdSnapshot=row["lineage_id_snapshot"],
            phaseNameSnapshot=row["phase_name_snapshot"],
            phaseOrdinalSnapshot=row["phase_ordinal_snapshot"],
            operation=GenerationOperation(row["operation"]),
            promptSnapshot=row["prompt_snapshot"],
            settings=settings,
            settingsSchemaVersion=row["settings_schema_version"],
            model=row["model"],
            candidateCount=row["candidate_count"],
            status=CandidateBatchStatus(row["status"]),
            selectedCandidateId=row["selected_candidate_id"],
            completedCandidates=row["completed_candidates"],
            failedCandidates=row["failed_candidates"],
            estimatedCostMicroUsd=estimated,
            estimatedCostUsd=format_micro_usd(estimated),
            observedCostMicroUsd=observed,
            observedCostUsd=format_micro_usd(observed) or "0.000000",
            pricingVersion=row["pricing_version"],
            previousRunStatus=RunStatus(row["previous_run_status"]),
            cancelRequestedAt=row["cancel_requested_at"],
            candidates=candidates,
            createdAt=row["created_at"],
            startedAt=row["started_at"],
            readyAt=row["ready_at"],
            resolvedAt=row["resolved_at"],
            completedAt=row["completed_at"],
            errorCode=row["error_code"],
            errorMessage=row["error_message"],
        )

    @staticmethod
    def _insert(connection, table: str, values: dict[str, Any]) -> None:
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        connection.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(values.values())
        )

    @staticmethod
    def _update(connection, table: str, identifier: str, values: dict[str, Any]) -> None:
        assignments = ", ".join(f"{key} = ?" for key in values)
        connection.execute(
            f"UPDATE {table} SET {assignments} WHERE id = ?", (*values.values(), identifier)
        )

    def _update_direct(self, table: str, identifier: str, values: dict[str, Any]) -> None:
        assignments = ", ".join(f"{key} = ?" for key in values)
        self.db.execute(
            f"UPDATE {table} SET {assignments} WHERE id = ?", (*values.values(), identifier)
        )
