from __future__ import annotations

from app.domain.models import (
    AppendRunPhaseRequest,
    CreateRunPhaseRequest,
    DeleteRunPhaseResponse,
    RunPhase,
    RunStatus,
    UpdateRunPhaseRequest,
)
from app.repositories.prompts import PromptImprovementRepository
from app.repositories.runs import RunRepository

from .errors import public_error


class PhaseService:
    def __init__(
        self, repository: RunRepository, prompt_repository: PromptImprovementRepository
    ) -> None:
        self.repository = repository
        self.prompt_repository = prompt_repository

    def list(self, run_id: str) -> list[RunPhase]:
        if self.repository.get(run_id) is None:
            raise public_error("not_found", "The requested run was not found.")
        return self.repository.phases(run_id)

    def append(self, run_id: str, request: AppendRunPhaseRequest) -> RunPhase:
        run = self.repository.get(run_id)
        if run is None:
            raise public_error("not_found", "The requested run was not found.")
        if run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
            raise public_error("run_active", "Stop the active run before adding a phase.")
        if run.status not in {
            RunStatus.DRAFT,
            RunStatus.COMPLETED,
            RunStatus.FAILED,
            RunStatus.CANCELED,
        }:
            raise public_error("invalid_transition", "A phase cannot be added in this state.")
        self._validate_improvement(request.promptImprovementId, request.prompt)
        budget = None if request.removeBudget else request.estimatedBudgetMicroUsd
        try:
            phase = self.repository.append_phase(
                run_id,
                request.name.strip(),
                request.prompt.strip(),
                request.requestedSteps,
                request.promptImprovementId,
                budget,
            )
        except ValueError as error:
            if str(error) == "operation_limit":
                raise public_error(
                    "operation_limit", "A run cannot exceed 50 provider operations."
                ) from error
            raise
        assert phase is not None
        return phase

    def update(self, run_id: str, phase_id: str, request: UpdateRunPhaseRequest) -> RunPhase:
        if request.promptImprovementId and request.prompt:
            self._validate_improvement(request.promptImprovementId, request.prompt)
        result = self.repository.update_planned_phase(
            run_id,
            phase_id,
            request.expectedRevision,
            request.name.strip() if request.name else None,
            request.prompt.strip() if request.prompt else None,
            request.requestedSteps,
            request.promptImprovementId,
        )
        messages = {
            "missing": ("not_found", "The requested phase was not found."),
            "immutable": ("phase_immutable", "Only planned phases can be edited."),
            "conflict": (
                "phase_conflict",
                "This phase changed in another view. Refresh before editing it again.",
            ),
            "limit": ("operation_limit", "A run cannot exceed 50 provider operations."),
        }
        if result in messages:
            code, message = messages[result]
            raise public_error(code, message)
        phase = self.repository.phase(run_id, phase_id)
        assert phase is not None
        return phase

    def delete(self, run_id: str, phase_id: str) -> DeleteRunPhaseResponse:
        result = self.repository.delete_planned_phase(run_id, phase_id)
        if result == "missing":
            raise public_error("not_found", "The requested phase was not found.")
        if result == "immutable":
            raise public_error("phase_immutable", "A phase with started work cannot be deleted.")
        return DeleteRunPhaseResponse(phaseId=phase_id, deleted=True)

    def _validate_improvement(self, improvement_id: str | None, prompt: str) -> None:
        if not improvement_id:
            return
        improvement = self.prompt_repository.get(improvement_id)
        if improvement is None or improvement.acceptedPrompt != prompt:
            raise public_error(
                "prompt_improvement_invalid",
                "The accepted prompt improvement does not match this phase prompt.",
            )


def phase_values(
    run_id: str,
    phases: list[CreateRunPhaseRequest],
    start_index: int,
    created_at: str,
) -> list[dict[str, object]]:
    values: list[dict[str, object]] = []
    cursor = start_index
    for ordinal, phase in enumerate(phases, 1):
        values.append(
            {
                "id": f"phase_{run_id[:20]}_{ordinal}",
                "run_id": run_id,
                "ordinal": ordinal,
                "name": phase.name.strip(),
                "prompt": phase.prompt.strip(),
                "requested_steps": phase.requestedSteps,
                "start_step_index": cursor,
                "end_step_index": cursor + phase.requestedSteps - 1,
                "completed_steps": 0,
                "status": "planned",
                "revision": 1,
                "prompt_improvement_id": phase.promptImprovementId,
                "created_at": created_at,
                "started_at": None,
                "completed_at": None,
            }
        )
        cursor += phase.requestedSteps
    return values
