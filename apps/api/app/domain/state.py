from app.domain.models import RunStatus, StepStatus

RUN_TRANSITIONS: dict[RunStatus, set[RunStatus]] = {
    RunStatus.DRAFT: {RunStatus.QUEUED},
    RunStatus.QUEUED: {RunStatus.RUNNING, RunStatus.CANCELED, RunStatus.FAILED},
    RunStatus.RUNNING: {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELED},
    RunStatus.COMPLETED: {RunStatus.QUEUED},
    RunStatus.FAILED: {RunStatus.QUEUED},
    RunStatus.CANCELED: {RunStatus.QUEUED},
}

STEP_TRANSITIONS: dict[StepStatus, set[StepStatus]] = {
    StepStatus.QUEUED: {StepStatus.RUNNING, StepStatus.CANCELED, StepStatus.FAILED},
    StepStatus.RUNNING: {StepStatus.COMPLETED, StepStatus.FAILED, StepStatus.CANCELED},
    StepStatus.COMPLETED: set(),
    StepStatus.FAILED: {StepStatus.QUEUED},
    StepStatus.CANCELED: set(),
}


def can_transition_run(current: RunStatus, target: RunStatus) -> bool:
    return target in RUN_TRANSITIONS[current]


def can_transition_step(current: StepStatus, target: StepStatus) -> bool:
    return target in STEP_TRANSITIONS[current]
