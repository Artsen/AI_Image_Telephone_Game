from __future__ import annotations

import json
from sqlite3 import Row
from typing import Any

from app.domain.models import (
    PromptDisposition,
    PromptImprovement,
    PromptImprovementResult,
    PromptImprovementStatus,
    PromptImprovementStyle,
    PromptPurpose,
    PromptUsageTelemetry,
    now_iso,
)
from app.services.pricing import format_micro_usd

from .database import Database


def prompt_contract(row: Row) -> PromptImprovement:
    result = (
        PromptImprovementResult.model_validate(json.loads(row["result_json"]))
        if row["result_json"]
        else None
    )
    return PromptImprovement(
        id=row["id"],
        runId=row["run_id"],
        phaseId=row["phase_id"],
        purpose=PromptPurpose(row["purpose"]),
        style=PromptImprovementStyle(row["style"]),
        originalPrompt=row["original_prompt"],
        improvedPrompt=row["improved_prompt"],
        acceptedPrompt=row["accepted_prompt"],
        result=result,
        contextArtifactId=row["context_artifact_id"],
        includedImageContext=bool(row["included_image_context"]),
        model=row["model"],
        resolvedModel=row["resolved_model"],
        templateVersion=row["template_version"],
        providerRequestId=row["provider_request_id"],
        usage=PromptUsageTelemetry(
            inputTokens=row["input_tokens"],
            cachedInputTokens=row["cached_input_tokens"],
            imageInputTokens=row["image_input_tokens"],
            outputTokens=row["output_tokens"],
            reasoningTokens=row["reasoning_tokens"],
            totalTokens=row["total_tokens"],
        ),
        estimatedCostMicroUsd=row["estimated_cost_micro_usd"],
        estimatedCostUsd=format_micro_usd(row["estimated_cost_micro_usd"]),
        pricingVersion=row["pricing_version"],
        latencyMs=row["latency_ms"],
        retryCount=row["retry_count"],
        status=PromptImprovementStatus(row["status"]),
        disposition=PromptDisposition(row["disposition"]),
        refusalMessage=row["refusal_message"],
        errorCode=row["error_code"],
        errorMessage=row["error_message"],
        mock=bool(row["mock"]),
        createdAt=row["created_at"],
        acceptedAt=row["accepted_at"],
        rejectedAt=row["rejected_at"],
    )


class PromptImprovementRepository:
    def __init__(self, database: Database) -> None:
        self.db = database

    def create(self, values: dict[str, Any]) -> PromptImprovement:
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        self.db.execute(
            f"INSERT INTO prompt_improvements ({columns}) VALUES ({placeholders})",
            tuple(values.values()),
        )
        result = self.get(values["id"])
        assert result is not None
        return result

    def get(self, improvement_id: str) -> PromptImprovement | None:
        row = self.db.query_one("SELECT * FROM prompt_improvements WHERE id = ?", (improvement_id,))
        return prompt_contract(row) if row else None

    def list_for_run(self, run_id: str) -> list[PromptImprovement]:
        return [
            prompt_contract(row)
            for row in self.db.query_all(
                """SELECT * FROM prompt_improvements WHERE run_id = ?
                ORDER BY created_at DESC""",
                (run_id,),
            )
        ]

    def accept(
        self,
        improvement_id: str,
        target_type: str,
        target_run_id: str | None,
        target_phase_id: str | None,
        accepted_prompt: str,
    ) -> str:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            item = connection.execute(
                "SELECT * FROM prompt_improvements WHERE id = ?", (improvement_id,)
            ).fetchone()
            if item is None:
                return "missing"
            if item["status"] != "succeeded" or not item["improved_prompt"]:
                return "unavailable"
            expected = (
                "initialGeneration"
                if target_type == "initialPrompt"
                else "iterationEdit"
                if target_type == "plannedPhase"
                else item["purpose"]
            )
            if item["purpose"] != expected:
                return "purpose"
            if item["disposition"] in {"accepted", "acceptedEdited"}:
                return "accepted"
            if item["disposition"] == "rejected":
                return "rejected"
            if target_type == "initialPrompt":
                run = connection.execute(
                    "SELECT status FROM runs WHERE id = ?", (target_run_id,)
                ).fetchone()
                if run is None:
                    return "target_missing"
                if run["status"] != "draft":
                    return "immutable"
                connection.execute(
                    """UPDATE runs SET initial_prompt = ?, initial_prompt_improvement_id = ?
                    WHERE id = ?""",
                    (accepted_prompt, improvement_id, target_run_id),
                )
            elif target_type == "plannedPhase":
                phase = connection.execute(
                    "SELECT status, run_id FROM run_phases WHERE id = ?", (target_phase_id,)
                ).fetchone()
                if phase is None or phase["run_id"] != target_run_id:
                    return "target_missing"
                if phase["status"] != "planned":
                    return "immutable"
                connection.execute(
                    """UPDATE run_phases SET prompt = ?, prompt_improvement_id = ?,
                    revision = revision + 1 WHERE id = ?""",
                    (accepted_prompt, improvement_id, target_phase_id),
                )
            edited = accepted_prompt != item["improved_prompt"]
            disposition = "acceptedEdited" if edited else "accepted"
            accepted_at = now_iso()
            connection.execute(
                """UPDATE prompt_improvements SET disposition = ?, accepted_prompt = ?,
                accepted_at = ?, run_id = COALESCE(?, run_id), phase_id = COALESCE(?, phase_id)
                WHERE id = ?""",
                (
                    disposition,
                    accepted_prompt,
                    accepted_at,
                    target_run_id,
                    target_phase_id,
                    improvement_id,
                ),
            )
        return disposition

    def reject(self, improvement_id: str) -> str:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT disposition FROM prompt_improvements WHERE id = ?", (improvement_id,)
            ).fetchone()
            if row is None:
                return "missing"
            if row["disposition"] == "rejected":
                return "rejected"
            if row["disposition"] in {"accepted", "acceptedEdited"}:
                return "accepted"
            connection.execute(
                """UPDATE prompt_improvements SET disposition = 'rejected', rejected_at = ?
                WHERE id = ?""",
                (now_iso(), improvement_id),
            )
        return "rejected"

    def delete(self, improvement_id: str) -> bool:
        return (
            self.db.execute_rowcount(
                "DELETE FROM prompt_improvements WHERE id = ?", (improvement_id,)
            )
            == 1
        )
