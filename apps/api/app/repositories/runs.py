from __future__ import annotations

from sqlite3 import Row
from typing import Any

from app.domain.models import Artifact, Run, RunStatus, Step, StepStatus, now_iso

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


def step_contract(row: Row) -> Step:
    return Step(
        id=row["id"],
        runId=row["run_id"],
        index=row["step_index"],
        status=StepStatus(row["status"]),
        inputArtifactId=row["input_artifact_id"],
        outputArtifactId=row["output_artifact_id"],
        model=row["model"],
        promptSnapshot=row["prompt_snapshot"],
        latencyMs=row["latency_ms"],
        retryCount=row["retry_count"],
        errorCode=row["error_code"],
        errorMessage=row["error_message"],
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
        steps = [
            step_contract(item)
            for item in self.db.query_all(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY step_index", (run_id,)
            )
        ]
        source = next((item for item in artifacts if item.id == row["source_artifact_id"]), None)
        return Run(
            id=row["id"],
            name=row["name"],
            status=RunStatus(row["status"]),
            sourceFileName=row["source_file_name"],
            sourceArtifactId=row["source_artifact_id"],
            prompt=row["prompt"],
            model=row["model"],
            requestedIterations=row["requested_iterations"],
            completedIterations=row["completed_iterations"],
            createdAt=row["created_at"],
            startedAt=row["started_at"],
            completedAt=row["completed_at"],
            totalLatencyMs=row["total_latency_ms"],
            sourceArtifact=source,
            steps=steps,
            artifacts=artifacts,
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

    def artifact_paths_for_run(self, run_id: str) -> list[str]:
        return [
            row["storage_path"]
            for row in self.db.query_all(
                "SELECT storage_path FROM artifacts WHERE run_id = ?", (run_id,)
            )
        ]

    def next_step_index(self, run_id: str) -> int:
        row = self.db.query_one(
            "SELECT COALESCE(MAX(step_index), 0) + 1 AS next_index FROM steps WHERE run_id = ?",
            (run_id,),
        )
        return int(row["next_index"]) if row else 1

    def delete(self, run_id: str) -> bool:
        return self.db.execute_rowcount("DELETE FROM runs WHERE id = ?", (run_id,)) == 1

    def recover_interrupted(self) -> int:
        interrupted_at = now_iso()
        self.db.execute(
            """UPDATE steps SET status = 'failed', error_code = 'interrupted',
            error_message = 'Generation was interrupted by an application restart.',
            completed_at = ? WHERE status IN ('queued', 'running')""",
            (interrupted_at,),
        )
        return self.db.execute_rowcount(
            """UPDATE runs SET status = 'failed', completed_at = ?
            WHERE status IN ('queued', 'running')""",
            (interrupted_at,),
        )
