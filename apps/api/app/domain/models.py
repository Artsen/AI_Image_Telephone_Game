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


class LocalJobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class CostBasis(StrEnum):
    PROVIDER_USAGE = "providerUsage"
    CATALOG_ESTIMATE = "catalogEstimate"
    MOCK = "mock"
    UNAVAILABLE = "unavailable"


class RunOriginType(StrEnum):
    UPLOADED_IMAGE = "uploadedImage"
    TEXT_PROMPT = "textPrompt"
    BRANCH = "branch"


class GenerationOperation(StrEnum):
    GENERATE = "generate"
    EDIT = "edit"


class SizeMode(StrEnum):
    AUTO = "auto"
    PRESET = "preset"
    CUSTOM = "custom"


class ImageGenerationSettings(Contract):
    model: str = "gpt-image-2"
    quality: str = "auto"
    sizeMode: SizeMode = SizeMode.AUTO
    size: str = "auto"
    width: int | None = None
    height: int | None = None
    outputFormat: str = "png"
    outputCompression: int | None = Field(default=None, ge=0, le=100)
    background: str = "auto"
    moderation: str = "auto"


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
    inputArtifactId: str | None
    outputArtifactId: str | None = None
    operation: GenerationOperation = GenerationOperation.EDIT
    settings: ImageGenerationSettings = Field(default_factory=ImageGenerationSettings)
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
    sourceFileName: str | None
    sourceArtifactId: str | None
    originType: RunOriginType = RunOriginType.UPLOADED_IMAGE
    lineageId: str
    parentRunId: str | None = None
    branchSourceArtifactId: str | None = None
    branchSourceRunIdSnapshot: str | None = None
    branchSourceRunNameSnapshot: str | None = None
    branchSourceStepIndex: int | None = None
    branchSourceFrameLabel: str | None = None
    branchedAt: str | None = None
    prompt: str
    initialPrompt: str | None = None
    iterationPrompt: str
    settings: ImageGenerationSettings = Field(default_factory=ImageGenerationSettings)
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
    operations: list[GenerationOperation]
    qualities: list[str]
    sizeModes: list[SizeMode]
    sizePresets: list[str]
    customSize: dict[str, int]
    outputFormats: list[str]
    compressionFormats: list[str]
    backgrounds: list[str]
    moderationLevels: list[str]
    moderationOperations: list[GenerationOperation]
    supportsTransparency: bool
    supportsInputFidelity: bool
    maxOutputs: int
    verifiedAt: str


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


class CreatePromptRunRequest(Contract):
    name: str = ""
    initialPrompt: str = Field(min_length=1, max_length=4000)
    iterationPrompt: str = Field(default="", max_length=4000)
    iterations: int = Field(default=5, ge=1, le=50)
    settings: ImageGenerationSettings
    estimatedBudgetMicroUsd: int | None = Field(default=None, ge=0)


class CostEstimateRequest(Contract):
    model: str
    size: str
    quality: str
    iterations: int = Field(ge=1, le=50)
    sourceWidth: int | None = Field(default=None, gt=0)
    sourceHeight: int | None = Field(default=None, gt=0)
    completedCostMicroUsd: int = Field(default=0, ge=0)
    mock: bool = False
    originType: RunOriginType = RunOriginType.UPLOADED_IMAGE
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)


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
    originType: RunOriginType
    initialPrompt: str | None
    iterationPrompt: str
    settings: ImageGenerationSettings
    generateOperations: int
    editOperations: int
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


class FrameReference(Contract):
    artifactId: str
    runId: str
    runName: str
    lineageId: str
    stepIndex: int | None = None
    label: str
    kind: str
    url: str
    width: int
    height: int
    createdAt: str


class SequenceBoundary(Contract):
    afterFrameIndex: int
    childRunId: str
    childRunName: str
    sourceLabel: str


class SequenceProjection(Contract):
    scope: str
    frames: list[FrameReference]
    boundaries: list[SequenceBoundary] = Field(default_factory=list)
    complete: bool = True
    warnings: list[str] = Field(default_factory=list)
    originType: RunOriginType
    firstOperation: GenerationOperation
    includesSourceFrame: bool
    generatedFrameCount: int
    driftBaseline: str


class LineageRun(Contract):
    id: str
    name: str
    status: RunStatus
    lineageId: str
    parentRunId: str | None
    branchSourceStepIndex: int | None
    branchSourceFrameLabel: str | None
    branchSourceRunNameSnapshot: str | None
    createdAt: str
    completedIterations: int
    requestedIterations: int
    originType: RunOriginType
    initialPrompt: str | None = None
    iterationPrompt: str


class Lineage(Contract):
    id: str
    runs: list[LineageRun]


class BranchRunRequest(Contract):
    artifactId: str
    name: str | None = None
    prompt: str | None = None
    model: str | None = None
    size: str | None = None
    quality: str | None = None
    outputFormat: str | None = None
    iterations: int = Field(default=5, ge=1, le=50)
    estimatedBudgetMicroUsd: int | None = Field(default=None, ge=0)
    settings: ImageGenerationSettings | None = None


class ComparisonRequest(Contract):
    artifactAId: str
    artifactBId: str


class DriftMetrics(Contract):
    ssim: float
    pHashDistance: int
    pHashNormalized: float
    colorDistance: float
    edgeSimilarity: float
    meanAbsoluteDifference: float
    driftIndex: float


class ComparisonAnalysis(Contract):
    id: str
    artifactAId: str
    artifactBId: str
    metrics: DriftMetrics
    metricVersion: str
    normalizationVersion: str
    normalizedWidth: int
    normalizedHeight: int
    createdAt: str
    cached: bool = False


class LocalAnalysisJob(Contract):
    id: str
    runId: str
    kind: str
    status: LocalJobStatus
    totalItems: int
    completedItems: int
    errorMessage: str | None = None
    cancelRequestedAt: str | None = None
    createdAt: str
    startedAt: str | None = None
    completedAt: str | None = None


class DriftPoint(Contract):
    frame: FrameReference
    previous: ComparisonAnalysis | None = None
    source: ComparisonAnalysis | None = None
    baseline: ComparisonAnalysis | None = None


class DriftSeries(Contract):
    runId: str
    sequence: SequenceProjection
    points: list[DriftPoint]
    job: LocalAnalysisJob | None = None
