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


class AttemptStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    RETRYING = "retrying"


class CostBasis(StrEnum):
    PROVIDER_USAGE = "providerUsage"
    CATALOG_ESTIMATE = "catalogEstimate"
    MOCK = "mock"
    UNAVAILABLE = "unavailable"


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


class UsageTelemetry(Contract):
    inputTextTokens: int | None = None
    cachedInputTextTokens: int | None = None
    inputImageTokens: int | None = None
    cachedInputImageTokens: int | None = None
    outputImageTokens: int | None = None
    totalTokens: int | None = None


class GenerationAttempt(Contract):
    id: str
    stepId: str
    attemptNumber: int
    status: AttemptStatus
    startedAt: str
    completedAt: str | None = None
    latencyMs: int | None = None
    providerRequestId: str | None = None
    providerStatusCode: int | None = None
    errorCode: str | None = None
    errorMessage: str | None = None
    retryDelayMs: int | None = None
    retryReason: str | None = None


class Step(Contract):
    id: str
    runId: str
    index: int
    status: StepStatus
    inputArtifactId: str
    outputArtifactId: str | None = None
    model: str
    resolvedModel: str | None = None
    size: str = "auto"
    quality: str = "medium"
    outputFormat: str = "png"
    promptSnapshot: str
    latencyMs: int | None = None
    retryCount: int = 0
    errorCode: str | None = None
    errorMessage: str | None = None
    providerRequestId: str | None = None
    usage: UsageTelemetry = Field(default_factory=UsageTelemetry)
    estimatedCostMicroUsd: int | None = None
    estimatedCostUsd: str | None = None
    costBasis: CostBasis | None = None
    pricingVersion: str | None = None
    costComplete: bool = False
    attempts: list[GenerationAttempt] = Field(default_factory=list)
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
    resolvedModel: str | None = None
    size: str = "auto"
    quality: str = "medium"
    outputFormat: str = "png"
    pricingVersion: str | None = None
    requestedIterations: int = 1
    completedIterations: int = 0
    createdAt: str
    startedAt: str | None = None
    completedAt: str | None = None
    totalLatencyMs: int | None = None
    estimatedCostMicroUsd: int = 0
    estimatedCostUsd: str = "0.000000"
    estimatedBudgetMicroUsd: int | None = None
    estimatedBudgetUsd: str | None = None
    stopRequestedAt: str | None = None
    stopReason: str | None = None
    stoppedAt: str | None = None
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
    estimatedBudgetMicroUsd: int | None = Field(default=None, ge=0)
    removeBudget: bool = False


class CostEstimateRequest(Contract):
    model: str
    size: str
    quality: str
    iterations: int = Field(ge=1, le=50)
    sourceWidth: int | None = Field(default=None, gt=0)
    sourceHeight: int | None = Field(default=None, gt=0)
    completedCostMicroUsd: int = Field(default=0, ge=0)
    mock: bool = False


class PricingCatalogSummary(Contract):
    provider: str
    model: str
    version: str
    currency: str
    effectiveDate: str
    verifiedAt: str
    sourceNote: str


class CostEstimate(Contract):
    pricingVersion: str
    currency: str
    iterations: int
    perStepEstimateMicroUsd: int | None
    perStepEstimateUsd: str | None
    totalEstimateMicroUsd: int | None
    totalEstimateUsd: str | None
    minimumEstimateMicroUsd: int
    minimumEstimateUsd: str
    maximumEstimateMicroUsd: int
    maximumEstimateUsd: str
    newEstimatedTotalMicroUsd: int
    newEstimatedTotalUsd: str
    estimateBasis: CostBasis
    includesInputTokenEstimate: bool
    assumptions: list[str]
    warning: str
    catalog: PricingCatalogSummary


class StopRunResponse(Contract):
    runId: str
    status: RunStatus
    stopRequestedAt: str | None
    stopReason: str
    message: str


class RetryStepResponse(Contract):
    runId: str
    stepIndex: int
    status: RunStatus
    attemptNumber: int


class RunTelemetry(Contract):
    runId: str
    runName: str
    status: RunStatus
    model: str
    resolvedModel: str | None
    size: str
    quality: str
    outputFormat: str
    requestedIterations: int
    completedIterations: int
    failedLogicalIterations: int
    totalAttempts: int
    totalRetries: int
    totalGenerationLatencyMs: int
    wallClockElapsedMs: int
    estimatedTotalCostMicroUsd: int
    estimatedTotalCostUsd: str
    estimatedAverageCostMicroUsd: int | None
    estimatedAverageCostUsd: str | None
    estimatedBudgetMicroUsd: int | None
    estimatedBudgetUsd: str | None
    remainingEstimatedBudgetMicroUsd: int | None
    remainingEstimatedBudgetUsd: str | None
    pricingVersion: str | None
    costComplete: bool
    usage: UsageTelemetry
    stopReason: str | None
    createdAt: str
    startedAt: str | None
    stoppedAt: str | None
    completedAt: str | None
    steps: list[Step]


class TelemetryExport(Contract):
    schemaVersion: str
    exportedAt: str
    disclaimer: str
    run: RunTelemetry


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
