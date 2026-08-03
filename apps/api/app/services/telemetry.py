from __future__ import annotations

import csv
import io
from datetime import UTC, datetime

from app.domain.models import (
    PromptAssistanceTotals,
    PromptDisposition,
    PromptUsageTelemetry,
    Run,
    RunTelemetry,
    TelemetryExport,
    UsageTelemetry,
    now_iso,
)
from app.repositories.prompts import PromptImprovementRepository
from app.services.pricing import format_micro_usd

DISCLAIMER = (
    "Cost values are estimates based on recorded usage and the app's pricing catalog. "
    "Your OpenAI invoice is the billing source of truth."
)


class TelemetryService:
    def __init__(self, prompts: PromptImprovementRepository | None = None) -> None:
        self.prompts = prompts

    def build(self, run: Run) -> RunTelemetry:
        attempts = [attempt for step in run.steps for attempt in step.attempts]
        candidates = [candidate for batch in run.candidateBatches for candidate in batch.candidates]
        candidate_attempts = [attempt for item in candidates for attempt in item.attempts]
        completed_steps = [step for step in run.steps if step.status.value == "completed"]
        failed_steps = [step for step in run.steps if step.status.value == "failed"]
        average = (
            round(run.estimatedCostMicroUsd / len(completed_steps)) if completed_steps else None
        )
        remaining = (
            max(0, run.estimatedBudgetMicroUsd - run.estimatedCostMicroUsd)
            if run.estimatedBudgetMicroUsd is not None
            else None
        )
        return RunTelemetry(
            runId=run.id,
            runName=run.name,
            status=run.status,
            model=run.model,
            resolvedModel=run.resolvedModel,
            size=run.size,
            quality=run.quality,
            outputFormat=run.outputFormat,
            originType=run.originType,
            initialPrompt=run.initialPrompt,
            iterationPrompt=run.iterationPrompt,
            settings=run.settings,
            generateOperations=sum(step.operation.value == "generate" for step in run.steps),
            editOperations=sum(step.operation.value == "edit" for step in run.steps),
            requestedIterations=run.requestedIterations,
            completedIterations=run.completedIterations,
            failedLogicalIterations=len(failed_steps),
            totalAttempts=len(attempts),
            totalRetries=sum(step.retryCount for step in run.steps),
            totalGenerationLatencyMs=sum(attempt.latencyMs or 0 for attempt in attempts),
            wallClockElapsedMs=self._wall_clock(run),
            estimatedTotalCostMicroUsd=run.estimatedCostMicroUsd,
            estimatedTotalCostUsd=format_micro_usd(run.estimatedCostMicroUsd) or "0.000000",
            estimatedAverageCostMicroUsd=average,
            estimatedAverageCostUsd=format_micro_usd(average),
            estimatedBudgetMicroUsd=run.estimatedBudgetMicroUsd,
            estimatedBudgetUsd=format_micro_usd(run.estimatedBudgetMicroUsd),
            remainingEstimatedBudgetMicroUsd=remaining,
            remainingEstimatedBudgetUsd=format_micro_usd(remaining),
            pricingVersion=run.pricingVersion,
            costComplete=all(step.costComplete for step in completed_steps),
            usage=self._usage(run),
            stopReason=run.stopReason,
            createdAt=run.createdAt,
            startedAt=run.startedAt,
            stoppedAt=run.stoppedAt,
            completedAt=run.completedAt,
            phaseCount=len(run.phases),
            currentPhase=next(
                (phase for phase in run.phases if phase.status.value in {"active", "failed"}),
                None,
            ),
            completedPhases=sum(phase.status.value == "completed" for phase in run.phases),
            plannedPhases=sum(phase.status.value == "planned" for phase in run.phases),
            phases=run.phases,
            promptAssistance=self._prompt_assistance(run.id),
            steps=run.steps,
            candidateBatchCount=len(run.candidateBatches),
            activeCandidateBatch=next(
                (
                    batch
                    for batch in run.candidateBatches
                    if batch.status.value in {"queued", "running", "awaitingSelection"}
                ),
                None,
            ),
            candidateProviderRequests=len(candidate_attempts),
            candidateTotalCostMicroUsd=sum(
                candidate.estimatedCostMicroUsd or 0 for candidate in candidates
            ),
            candidateTotalCostUsd=format_micro_usd(
                sum(candidate.estimatedCostMicroUsd or 0 for candidate in candidates)
            )
            or "0.000000",
            candidateRetryTotal=sum(candidate.retryCount for candidate in candidates),
            candidateBranchCount=sum(candidate.branchCount for candidate in candidates),
            candidateBatches=run.candidateBatches,
        )

    def export(self, run: Run) -> TelemetryExport:
        return TelemetryExport(
            schemaVersion="1.0",
            exportedAt=now_iso(),
            disclaimer=DISCLAIMER,
            run=self.build(run),
        )

    def csv(self, run: Run) -> str:
        output = io.StringIO(newline="")
        fields = [
            "rowType",
            "runId",
            "runName",
            "iteration",
            "attempt",
            "stepStatus",
            "originType",
            "operation",
            "initialPrompt",
            "iterationPrompt",
            "promptSnapshot",
            "phaseId",
            "phaseOrdinal",
            "phaseNameSnapshot",
            "phaseStepIndex",
            "attemptStatus",
            "model",
            "size",
            "quality",
            "outputFormat",
            "sizeMode",
            "width",
            "height",
            "outputCompression",
            "background",
            "moderation",
            "latencyMs",
            "retryDelayMs",
            "requestId",
            "inputTextTokens",
            "inputImageTokens",
            "outputImageTokens",
            "estimatedStepCostUsd",
            "costBasis",
            "pricingVersion",
            "errorCode",
            "errorMessage",
            "startedAt",
            "completedAt",
            "candidateBatchId",
            "candidateId",
            "candidateOrdinal",
            "candidateStatus",
            "candidateSelected",
        ]
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for step in run.steps:
            for attempt in step.attempts:
                writer.writerow(
                    {
                        "rowType": "stepAttempt",
                        "runId": run.id,
                        "runName": run.name,
                        "iteration": step.index,
                        "attempt": attempt.attemptNumber,
                        "stepStatus": step.status.value,
                        "originType": run.originType.value,
                        "operation": step.operation.value,
                        "initialPrompt": run.initialPrompt,
                        "iterationPrompt": run.iterationPrompt,
                        "promptSnapshot": step.promptSnapshot,
                        "phaseId": step.phaseId,
                        "phaseOrdinal": step.phaseOrdinalSnapshot,
                        "phaseNameSnapshot": step.phaseNameSnapshot,
                        "phaseStepIndex": step.phaseStepIndex,
                        "attemptStatus": attempt.status.value,
                        "model": step.model,
                        "size": step.size,
                        "quality": step.quality,
                        "outputFormat": step.outputFormat,
                        "sizeMode": step.settings.sizeMode.value,
                        "width": step.settings.width,
                        "height": step.settings.height,
                        "outputCompression": step.settings.outputCompression,
                        "background": step.settings.background,
                        "moderation": step.settings.moderation,
                        "latencyMs": attempt.latencyMs,
                        "retryDelayMs": attempt.retryDelayMs,
                        "requestId": attempt.providerRequestId,
                        "inputTextTokens": step.usage.inputTextTokens,
                        "inputImageTokens": step.usage.inputImageTokens,
                        "outputImageTokens": step.usage.outputImageTokens,
                        "estimatedStepCostUsd": step.estimatedCostUsd,
                        "costBasis": step.costBasis.value if step.costBasis else None,
                        "pricingVersion": step.pricingVersion,
                        "errorCode": attempt.errorCode,
                        "errorMessage": attempt.errorMessage,
                        "startedAt": attempt.startedAt,
                        "completedAt": attempt.completedAt,
                    }
                )
        for batch in run.candidateBatches:
            for candidate in batch.candidates:
                for attempt in candidate.attempts:
                    writer.writerow(
                        {
                            "rowType": "candidateAttempt",
                            "runId": run.id,
                            "runName": run.name,
                            "iteration": batch.targetStepIndex,
                            "attempt": attempt.attemptNumber,
                            "stepStatus": batch.status.value,
                            "originType": run.originType.value,
                            "operation": batch.operation.value,
                            "initialPrompt": run.initialPrompt,
                            "iterationPrompt": run.iterationPrompt,
                            "promptSnapshot": batch.promptSnapshot,
                            "phaseId": batch.phaseId,
                            "phaseOrdinal": batch.phaseOrdinalSnapshot,
                            "phaseNameSnapshot": batch.phaseNameSnapshot,
                            "phaseStepIndex": batch.phaseStepIndex,
                            "attemptStatus": attempt.status.value,
                            "model": batch.model,
                            "size": batch.settings.size,
                            "quality": batch.settings.quality,
                            "outputFormat": batch.settings.outputFormat,
                            "sizeMode": batch.settings.sizeMode.value,
                            "width": batch.settings.width,
                            "height": batch.settings.height,
                            "outputCompression": batch.settings.outputCompression,
                            "background": batch.settings.background,
                            "moderation": batch.settings.moderation,
                            "latencyMs": attempt.latencyMs,
                            "retryDelayMs": attempt.retryDelayMs,
                            "requestId": attempt.providerRequestId,
                            "inputTextTokens": candidate.usage.inputTextTokens,
                            "inputImageTokens": candidate.usage.inputImageTokens,
                            "outputImageTokens": candidate.usage.outputImageTokens,
                            "estimatedStepCostUsd": candidate.estimatedCostUsd,
                            "costBasis": (
                                candidate.costBasis.value if candidate.costBasis else None
                            ),
                            "pricingVersion": candidate.pricingVersion,
                            "errorCode": attempt.errorCode,
                            "errorMessage": attempt.errorMessage,
                            "startedAt": attempt.startedAt,
                            "completedAt": attempt.completedAt,
                            "candidateBatchId": batch.id,
                            "candidateId": candidate.id,
                            "candidateOrdinal": candidate.ordinal,
                            "candidateStatus": candidate.status.value,
                            "candidateSelected": batch.selectedCandidateId == candidate.id,
                        }
                    )
        return output.getvalue()

    def _prompt_assistance(self, run_id: str) -> PromptAssistanceTotals:
        items = self.prompts.list_for_run(run_id) if self.prompts else []
        usage_fields = PromptUsageTelemetry.model_fields
        usage = {
            name: (
                sum(value for item in items if (value := getattr(item.usage, name)) is not None)
                if any(getattr(item.usage, name) is not None for item in items)
                else None
            )
            for name in usage_fields
        }
        cost = sum(item.estimatedCostMicroUsd or 0 for item in items)
        return PromptAssistanceTotals(
            requestCount=len(items),
            acceptedCount=sum(
                item.disposition in {PromptDisposition.ACCEPTED, PromptDisposition.ACCEPTED_EDITED}
                for item in items
            ),
            estimatedCostMicroUsd=cost,
            estimatedCostUsd=format_micro_usd(cost) or "0.000000",
            usage=PromptUsageTelemetry(**usage),
        )

    @staticmethod
    def _usage(run: Run) -> UsageTelemetry:
        names = UsageTelemetry.model_fields
        values: dict[str, int | None] = {}
        for name in names:
            reported = [getattr(step.usage, name) for step in run.steps]
            values[name] = (
                sum(value for value in reported if value is not None)
                if any(value is not None for value in reported)
                else None
            )
        return UsageTelemetry(**values)

    @staticmethod
    def _wall_clock(run: Run) -> int:
        if not run.startedAt:
            return 0
        start = datetime.fromisoformat(run.startedAt.replace("Z", "+00:00"))
        end = (
            datetime.fromisoformat(run.completedAt.replace("Z", "+00:00"))
            if run.completedAt
            else datetime.now(UTC)
        )
        return max(0, round((end - start).total_seconds() * 1000))
