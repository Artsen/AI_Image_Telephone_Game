from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class Contract(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")


class RunStatus(StrEnum):
    DRAFT = "draft"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class StepStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class Artifact(Contract):
    id: str
    runId: str
    stepId: str | None
    kind: str
    displayName: str
    mediaType: str
    sizeBytes: int
    width: int
    height: int
    createdAt: str
    url: str
    downloadUrl: str


class Step(Contract):
    id: str
    runId: str
    index: int
    status: StepStatus
    inputArtifactId: str
    outputArtifactId: str | None = None
    model: str
    promptSnapshot: str
    latencyMs: int | None = None
    retryCount: int = 0
    errorCode: str | None = None
    errorMessage: str | None = None
    createdAt: str
    startedAt: str | None = None
    completedAt: str | None = None


class Run(Contract):
    id: str
    name: str
    status: RunStatus
    sourceFileName: str
    sourceArtifactId: str
    prompt: str
    model: str
    requestedIterations: int = 1
    completedIterations: int = 0
    createdAt: str
    startedAt: str | None = None
    completedAt: str | None = None
    totalLatencyMs: int | None = None
    sourceArtifact: Artifact | None = None
    steps: list[Step] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)


class ModelCapabilities(Contract):
    id: str
    label: str
    deprecated: bool
    supportsEditing: bool
    supportsMask: bool
    supportsPartialImages: bool
    supportedSizes: list[str]
    supportedQualities: list[str]
    supportedFormats: list[str]


class RuntimeConfiguration(Contract):
    apiVersion: str
    defaultModel: str
    models: list[ModelCapabilities]
    apiKeyConfigured: bool
    mockGeneration: bool
    maxUploadBytes: int
    supportedMediaTypes: list[str]


class Health(Contract):
    status: str
    version: str


class ReadinessCheck(Contract):
    status: str
    detail: str


class Readiness(Contract):
    status: str
    checks: dict[str, ReadinessCheck]


class ToolManifest(Contract):
    schemaVersion: str
    id: str
    name: str
    description: str
    version: str
    category: str
    capabilities: list[str]
    apiVersion: str
    healthEndpoint: str
    readinessEndpoint: str


class ErrorDetail(Contract):
    code: str
    message: str
    requestId: str
    details: list[dict[str, object]] | None = None


class ErrorResponse(Contract):
    error: ErrorDetail


class ContinueRunRequest(Contract):
    additionalIterations: int = Field(ge=1, le=50)


class RunStatusResponse(Contract):
    runId: str
    status: RunStatus
    currentStep: int | None
    requestedIterations: int
    completedIterations: int
    progressPercent: int
    elapsedMs: int


class DeleteRunResponse(Contract):
    runId: str
    deleted: bool
    deletedFiles: int
    cleanupPending: bool
