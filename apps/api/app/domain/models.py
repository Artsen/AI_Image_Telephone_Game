from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal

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
    AWAITING_SELECTION = "awaitingSelection"


class StepStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    AWAITING_SELECTION = "awaitingSelection"


class StepExecutionMode(StrEnum):
    SINGLE = "single"
    CANDIDATE_SET = "candidateSet"


class CandidateBatchStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_SELECTION = "awaitingSelection"
    RESOLVED = "resolved"
    FAILED = "failed"
    CANCELED = "canceled"


class CandidateStatus(StrEnum):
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


class LocalJobKind(StrEnum):
    DRIFT_ANALYSIS = "driftAnalysis"
    MEDIA_EXPORT = "mediaExport"


class ExportFormat(StrEnum):
    MP4 = "mp4"
    GIF = "gif"
    ANIMATED_WEBP = "animatedWebp"
    CONTACT_SHEET = "contactSheet"
    SEQUENCE_ZIP = "sequenceZip"


class ExportScope(StrEnum):
    RUN = "run"
    LINEAGE_PATH = "lineagePath"


class ExportStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class ResolutionMode(StrEnum):
    SOURCE_MAXIMUM = "sourceMaximum"
    PRESET = "preset"
    CUSTOM = "custom"


class FitMode(StrEnum):
    CONTAIN = "contain"
    COVER = "cover"
    STRETCH = "stretch"


class CostBasis(StrEnum):
    PROVIDER_USAGE = "providerUsage"
    CATALOG_ESTIMATE = "catalogEstimate"
    MOCK = "mock"
    UNAVAILABLE = "unavailable"
    CANDIDATE_SET = "candidateSet"


class RunOriginType(StrEnum):
    UPLOADED_IMAGE = "uploadedImage"
    TEXT_PROMPT = "textPrompt"
    BRANCH = "branch"


class GenerationOperation(StrEnum):
    GENERATE = "generate"
    EDIT = "edit"


class PhaseStatus(StrEnum):
    PLANNED = "planned"
    ACTIVE = "active"
    PAUSED = "paused"
    FAILED = "failed"
    COMPLETED = "completed"


class PromptPurpose(StrEnum):
    INITIAL_GENERATION = "initialGeneration"
    ITERATION_EDIT = "iterationEdit"


class PromptImprovementStyle(StrEnum):
    FAITHFUL = "faithful"
    CONCISE = "concise"
    CONTROLLED = "controlled"
    CREATIVE = "creative"


class PromptImprovementStatus(StrEnum):
    SUCCEEDED = "succeeded"
    REFUSED = "refused"
    FAILED = "failed"


class PromptDisposition(StrEnum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    ACCEPTED_EDITED = "acceptedEdited"
    REJECTED = "rejected"
    UNUSED = "unused"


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


class CandidateAttempt(Contract):
    id: str
    candidateId: str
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


class Candidate(Contract):
    id: str
    batchId: str
    ordinal: int
    status: CandidateStatus
    artifactId: str | None = None
    artifact: Artifact | None = None
    latencyMs: int | None = None
    retryCount: int = 0
    providerRequestId: str | None = None
    resolvedModel: str | None = None
    usage: UsageTelemetry = Field(default_factory=lambda: UsageTelemetry())
    estimatedCostMicroUsd: int | None = None
    estimatedCostUsd: str | None = None
    costBasis: CostBasis | None = None
    pricingVersion: str | None = None
    costComplete: bool = False
    errorCode: str | None = None
    errorMessage: str | None = None
    attempts: list[CandidateAttempt] = Field(default_factory=list)
    branchCount: int = 0
    createdAt: str
    startedAt: str | None = None
    completedAt: str | None = None
    selectedAt: str | None = None


class CandidateBatch(Contract):
    id: str
    runId: str
    phaseId: str
    targetStepId: str
    targetStepIndex: int
    phaseStepIndex: int
    sourceArtifactId: str
    sourceRunNameSnapshot: str
    sourceFrameLabel: str
    sourceWidth: int
    sourceHeight: int
    sourceMediaType: str
    lineageIdSnapshot: str
    phaseNameSnapshot: str
    phaseOrdinalSnapshot: int
    operation: GenerationOperation
    promptSnapshot: str
    settings: ImageGenerationSettings
    settingsSchemaVersion: str
    model: str
    candidateCount: int
    status: CandidateBatchStatus
    selectedCandidateId: str | None = None
    completedCandidates: int = 0
    failedCandidates: int = 0
    estimatedCostMicroUsd: int | None = None
    estimatedCostUsd: str | None = None
    observedCostMicroUsd: int = 0
    observedCostUsd: str = "0.000000"
    pricingVersion: str | None = None
    previousRunStatus: RunStatus
    cancelRequestedAt: str | None = None
    candidates: list[Candidate] = Field(default_factory=list)
    createdAt: str
    startedAt: str | None = None
    readyAt: str | None = None
    resolvedAt: str | None = None
    completedAt: str | None = None
    errorCode: str | None = None
    errorMessage: str | None = None


class UsageTelemetry(Contract):
    inputTextTokens: int | None = None
    cachedInputTextTokens: int | None = None
    inputImageTokens: int | None = None
    cachedInputImageTokens: int | None = None
    outputImageTokens: int | None = None
    totalTokens: int | None = None


class PromptUsageTelemetry(Contract):
    inputTokens: int | None = None
    cachedInputTokens: int | None = None
    imageInputTokens: int | None = None
    outputTokens: int | None = None
    reasoningTokens: int | None = None
    totalTokens: int | None = None


class RunPhase(Contract):
    id: str
    runId: str
    ordinal: int
    name: str
    prompt: str
    requestedSteps: int
    startStepIndex: int
    endStepIndex: int
    completedSteps: int = 0
    status: PhaseStatus = PhaseStatus.PLANNED
    revision: int = 1
    estimatedCostMicroUsd: int | None = None
    estimatedCostUsd: str | None = None
    observedCostMicroUsd: int = 0
    observedCostUsd: str = "0.000000"
    attempts: int = 0
    retries: int = 0
    generationLatencyMs: int = 0
    createdAt: str
    startedAt: str | None = None
    completedAt: str | None = None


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
    executionMode: StepExecutionMode = StepExecutionMode.SINGLE
    candidateBatchId: str | None = None
    settings: ImageGenerationSettings = Field(default_factory=ImageGenerationSettings)
    model: str
    resolvedModel: str | None = None
    size: str = "auto"
    quality: str = "medium"
    outputFormat: str = "png"
    promptSnapshot: str
    phaseId: str | None = None
    phaseStepIndex: int | None = None
    phaseNameSnapshot: str | None = None
    phaseOrdinalSnapshot: int | None = None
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
    candidateBatchIdSnapshot: str | None = None
    candidateIdSnapshot: str | None = None
    candidateOrdinalSnapshot: int | None = None
    candidateSourceLabel: str | None = None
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
    phases: list[RunPhase] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    candidateBatches: list[CandidateBatch] = Field(default_factory=list)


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
    promptAssistant: PromptAssistantCapabilities
    candidateSets: CandidateSetCapabilities


class CandidateSetCapabilities(Contract):
    available: bool
    minimumCandidateCount: int = 2
    maximumCandidateCount: int = 4
    workerCount: int = 1
    supportedOperations: list[GenerationOperation] = Field(
        default_factory=lambda: [GenerationOperation.EDIT]
    )
    mockVariation: bool = False
    documentationVerifiedAt: str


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


class CreateRunPhaseRequest(Contract):
    name: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=4000)
    requestedSteps: int = Field(ge=1, le=50)
    promptImprovementId: str | None = None


class AppendRunPhaseRequest(CreateRunPhaseRequest):
    estimatedBudgetMicroUsd: int | None = Field(default=None, ge=0)
    removeBudget: bool = False
    startImmediately: bool = False


class CandidateNewPhaseRequest(CreateRunPhaseRequest):
    pass


class CreateCandidateBatchRequest(Contract):
    candidateCount: int = Field(default=4, ge=2, le=4)
    newPhase: CandidateNewPhaseRequest | None = None
    estimatedBudgetMicroUsd: int | None = Field(default=None, ge=0)
    removeBudget: bool = False
    startImmediately: bool = True


class SelectCandidateRequest(Contract):
    candidateId: str


class SelectCandidateResponse(Contract):
    candidateBatch: CandidateBatch
    step: Step
    run: Run
    generationQueued: bool


class CandidateEstimateRequest(Contract):
    runId: str
    candidateCount: int = Field(ge=2, le=4)
    newPhase: CandidateNewPhaseRequest | None = None


class CandidateEstimate(Contract):
    runId: str
    candidateCount: int
    perCandidateMinimumMicroUsd: int
    perCandidateMinimumUsd: str
    perCandidateMaximumMicroUsd: int
    perCandidateMaximumUsd: str
    batchMinimumMicroUsd: int
    batchMinimumUsd: str
    batchMaximumMicroUsd: int
    batchMaximumUsd: str
    remainingPhaseMaximumMicroUsd: int
    remainingPhaseMaximumUsd: str
    projectedRunTotalMicroUsd: int
    projectedRunTotalUsd: str
    currentCostMicroUsd: int
    currentCostUsd: str
    budgetRemainingMicroUsd: int | None = None
    budgetRemainingUsd: str | None = None
    pricingVersion: str
    assumptions: list[str]
    warning: str


class CandidateBranchRequest(Contract):
    name: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=4000)
    model: str | None = None
    size: str | None = None
    quality: str | None = None
    outputFormat: str | None = None
    iterations: int = Field(default=5, ge=1, le=50)
    estimatedBudgetMicroUsd: int | None = Field(default=None, ge=0)
    settings: ImageGenerationSettings | None = None


class UpdateRunPhaseRequest(Contract):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    prompt: str | None = Field(default=None, min_length=1, max_length=4000)
    requestedSteps: int | None = Field(default=None, ge=1, le=50)
    expectedRevision: int = Field(ge=1)
    promptImprovementId: str | None = None


class DeleteRunPhaseResponse(Contract):
    phaseId: str
    deleted: bool


class CreatePromptRunRequest(Contract):
    name: str = ""
    initialPrompt: str = Field(min_length=1, max_length=4000)
    iterationPrompt: str = Field(default="", max_length=4000)
    iterations: int = Field(default=5, ge=1, le=50)
    phases: list[CreateRunPhaseRequest] | None = None
    initialPromptImprovementId: str | None = None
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
    phaseCount: int = 0
    currentPhase: RunPhase | None = None
    completedPhases: int = 0
    plannedPhases: int = 0
    phases: list[RunPhase] = Field(default_factory=list)
    promptAssistance: PromptAssistanceTotals = Field(
        default_factory=lambda: PromptAssistanceTotals()
    )
    steps: list[Step]
    candidateBatchCount: int = 0
    activeCandidateBatch: CandidateBatch | None = None
    candidateProviderRequests: int = 0
    candidateTotalCostMicroUsd: int = 0
    candidateTotalCostUsd: str = "0.000000"
    candidateRetryTotal: int = 0
    candidateBranchCount: int = 0
    candidateBatches: list[CandidateBatch] = Field(default_factory=list)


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
    operation: GenerationOperation | None = None
    promptSnapshot: str | None = None
    originType: RunOriginType
    mediaType: str
    branchBoundaryBefore: bool = False
    branchBoundaryLabel: str | None = None
    phaseId: str | None = None
    phaseName: str | None = None
    phaseOrdinal: int | None = None
    phaseStepIndex: int | None = None
    phaseBoundaryBefore: bool = False
    candidateBatchId: str | None = None
    candidateId: str | None = None
    candidateOrdinal: int | None = None
    candidateSelected: bool = False
    candidateCommitted: bool = False
    url: str
    width: int
    height: int
    createdAt: str


class SequenceBoundary(Contract):
    afterFrameIndex: int
    childRunId: str
    childRunName: str
    sourceLabel: str


class PhaseBoundary(Contract):
    beforeFrameIndex: int
    phaseId: str
    phaseName: str
    phaseOrdinal: int


class SequenceProjection(Contract):
    scope: str
    frames: list[FrameReference]
    boundaries: list[SequenceBoundary] = Field(default_factory=list)
    phaseBoundaries: list[PhaseBoundary] = Field(default_factory=list)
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


class LocalJob(Contract):
    id: str
    kind: LocalJobKind
    status: LocalJobStatus
    runId: str | None = None
    lineageId: str | None = None
    exportId: str | None = None
    totalItems: int
    completedItems: int
    progressPercent: int = Field(default=0, ge=0, le=100)
    stage: str = "queued"
    message: str | None = None
    errorCode: str | None = None
    errorMessage: str | None = None
    cancelRequestedAt: str | None = None
    createdAt: str
    startedAt: str | None = None
    completedAt: str | None = None


# Backward-compatible name retained for drift-analysis imports.
LocalAnalysisJob = LocalJob


class ExportBaseSettings(Contract):
    sequenceScope: ExportScope = ExportScope.RUN
    startFrameIndex: int = Field(default=0, ge=0, le=50)
    endFrameIndex: int | None = Field(default=None, ge=0, le=50)
    resolutionMode: ResolutionMode = ResolutionMode.PRESET
    width: int | None = Field(default=1280, ge=64, le=3840)
    height: int | None = Field(default=720, ge=64, le=3840)
    fitMode: FitMode = FitMode.CONTAIN
    backgroundColor: str = Field(default="#111111", pattern=r"^#[0-9A-Fa-f]{6}$")
    frameDurationMs: int = Field(default=500, ge=100, le=10000)
    firstFrameHoldMs: int = Field(default=0, ge=0, le=30000)
    lastFrameHoldMs: int = Field(default=0, ge=0, le=30000)
    includeFrameLabels: bool = True
    includeBranchLabels: bool = True
    includePhaseLabels: bool = False
    includePromptCaptions: bool = False
    promptCaptionMaxCharacters: int = Field(default=160, ge=20, le=500)
    outputName: str = Field(default="image-telephone-export", min_length=1, max_length=120)


class Mp4ExportSettings(ExportBaseSettings):
    format: Literal[ExportFormat.MP4] = ExportFormat.MP4
    qualityPreset: Literal["high", "balanced", "small"] = "balanced"


class GifExportSettings(ExportBaseSettings):
    format: Literal[ExportFormat.GIF] = ExportFormat.GIF
    loopCount: int = Field(default=0, ge=0, le=100)
    dithering: bool = True
    optimizeColors: bool = True


class AnimatedWebpExportSettings(ExportBaseSettings):
    format: Literal[ExportFormat.ANIMATED_WEBP] = ExportFormat.ANIMATED_WEBP
    loopCount: int = Field(default=0, ge=0, le=100)
    quality: int = Field(default=80, ge=0, le=100)
    lossless: bool = False
    effort: Literal["fast", "balanced", "best"] = "balanced"


class ContactSheetExportSettings(ExportBaseSettings):
    format: Literal[ExportFormat.CONTACT_SHEET] = ExportFormat.CONTACT_SHEET
    outputFormat: Literal["png", "jpeg"] = "png"
    columns: int = Field(default=4, ge=2, le=8)
    cellWidth: int = Field(default=320, ge=96, le=1024)
    padding: int = Field(default=16, ge=0, le=64)
    header: bool = True
    includePromptExcerpts: bool = False


class SequenceZipExportSettings(ExportBaseSettings):
    format: Literal[ExportFormat.SEQUENCE_ZIP] = ExportFormat.SEQUENCE_ZIP
    frameMode: Literal["original", "rendered"] = "original"
    includeJsonManifest: bool = True
    includeCsvManifest: bool = True
    includeTelemetrySummary: bool = False
    includeContactSheet: bool = False


ExportSettings = Annotated[
    Mp4ExportSettings
    | GifExportSettings
    | AnimatedWebpExportSettings
    | ContactSheetExportSettings
    | SequenceZipExportSettings,
    Field(discriminator="format"),
]


class ExportFrame(Contract):
    exportId: str
    ordinal: int
    artifactId: str | None
    artifactIdSnapshot: str
    runIdSnapshot: str
    runNameSnapshot: str
    lineageId: str
    stepIndex: int | None
    label: str
    kind: str
    operation: GenerationOperation | None
    promptSnapshot: str | None
    width: int
    height: int
    mediaType: str
    branchBoundaryBefore: bool
    branchBoundaryLabel: str | None
    phaseIdSnapshot: str | None = None
    phaseNameSnapshot: str | None = None
    phaseOrdinalSnapshot: int | None = None
    phaseStepIndex: int | None = None
    phaseBoundaryBefore: bool = False
    candidateBatchIdSnapshot: str | None = None
    candidateIdSnapshot: str | None = None
    candidateOrdinalSnapshot: int | None = None
    candidateCountSnapshot: int | None = None
    createdAt: str


class ExportArtifact(Contract):
    id: str
    exportId: str
    fileName: str
    mediaType: str
    sizeBytes: int
    width: int | None = None
    height: int | None = None
    durationMs: int | None = None
    frameCount: int
    codec: str | None = None
    createdAt: str
    downloadUrl: str
    previewUrl: str | None = None


class MediaExport(Contract):
    id: str
    sourceRunId: str | None
    lineageId: str
    sourceRunNameSnapshot: str
    sourceLineageNameSnapshot: str | None = None
    scope: ExportScope
    format: ExportFormat
    status: ExportStatus
    settings: ExportSettings
    settingsSchemaVersion: str
    sequenceProjectionVersion: str
    frameCount: int
    durationMs: int | None = None
    width: int | None = None
    height: int | None = None
    codec: str | None = None
    renderTimeMs: int | None = None
    encodeTimeMs: int | None = None
    errorCode: str | None = None
    errorMessage: str | None = None
    createdAt: str
    startedAt: str | None = None
    completedAt: str | None = None
    frames: list[ExportFrame] = Field(default_factory=list)
    artifact: ExportArtifact | None = None
    job: LocalJob | None = None
    retryAvailable: bool = False


class ExportFormatCapability(Contract):
    format: ExportFormat
    available: bool
    reason: str | None = None
    maxFrames: int
    maxPixelCount: int
    maxDurationMs: int | None = None


class ExportDefaults(Contract):
    width: int = 1280
    height: int = 720
    fitMode: FitMode = FitMode.CONTAIN
    backgroundColor: str = "#111111"
    frameDurationMs: int = 500


class ExportCapabilities(Contract):
    supportedFormats: list[ExportFormat]
    formats: list[ExportFormatCapability]
    mp4Available: bool
    gifAvailable: bool = True
    animatedWebpAvailable: bool
    contactSheetAvailable: bool = True
    sequenceZipAvailable: bool = True
    ffmpegVersion: str | None = None
    h264Encoder: str | None = None
    ffprobeAvailable: bool = False
    pillowAnimatedWebpSupport: bool
    presets: dict[str, list[int]]
    defaults: ExportDefaults = Field(default_factory=ExportDefaults)
    warnings: list[str] = Field(default_factory=list)
    capabilityVersion: str = "image-telephone-export-capabilities-v1"
    documentationVerifiedAt: str


class ExportDeleteResponse(Contract):
    exportId: str
    deleted: bool
    deletedFiles: int
    cleanupPending: bool


class ExportPreviewRequest(Contract):
    runId: str
    sequenceScope: ExportScope = ExportScope.RUN
    frameOrdinal: int = Field(ge=0, le=50)
    resolutionMode: ResolutionMode = ResolutionMode.PRESET
    width: int = Field(default=640, ge=64, le=1920)
    height: int = Field(default=360, ge=64, le=1920)
    fitMode: FitMode = FitMode.CONTAIN
    backgroundColor: str = Field(default="#111111", pattern=r"^#[0-9A-Fa-f]{6}$")
    includeFrameLabels: bool = True
    includeBranchLabels: bool = True
    includePhaseLabels: bool = False
    includePromptCaptions: bool = False
    promptCaptionMaxCharacters: int = Field(default=160, ge=20, le=500)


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


class PromptImprovementResult(Contract):
    improvedPrompt: str = Field(min_length=1, max_length=4000)
    summary: str = Field(min_length=1, max_length=500)
    preservedIntent: list[str] = Field(default_factory=list, max_length=8)
    assumptions: list[str] = Field(default_factory=list, max_length=8)
    warnings: list[str] = Field(default_factory=list, max_length=8)


class CreatePromptImprovementRequest(Contract):
    purpose: PromptPurpose
    style: PromptImprovementStyle = PromptImprovementStyle.FAITHFUL
    originalPrompt: str = Field(min_length=1, max_length=4000)
    runId: str | None = None
    phaseId: str | None = None
    contextArtifactId: str | None = None
    includeImageContext: bool = False


class AcceptPromptImprovementRequest(Contract):
    targetType: Literal["initialPrompt", "plannedPhase", "newPhaseDraft"]
    targetRunId: str | None = None
    targetPhaseId: str | None = None
    acceptedPrompt: str = Field(min_length=1, max_length=4000)


class PromptImprovement(Contract):
    id: str
    runId: str | None = None
    phaseId: str | None = None
    purpose: PromptPurpose
    style: PromptImprovementStyle
    originalPrompt: str
    improvedPrompt: str | None = None
    acceptedPrompt: str | None = None
    result: PromptImprovementResult | None = None
    contextArtifactId: str | None = None
    includedImageContext: bool = False
    model: str
    resolvedModel: str | None = None
    templateVersion: str
    providerRequestId: str | None = None
    usage: PromptUsageTelemetry = Field(default_factory=PromptUsageTelemetry)
    estimatedCostMicroUsd: int | None = None
    estimatedCostUsd: str | None = None
    pricingVersion: str
    latencyMs: int | None = None
    retryCount: int = 0
    status: PromptImprovementStatus
    disposition: PromptDisposition = PromptDisposition.PENDING
    refusalMessage: str | None = None
    errorCode: str | None = None
    errorMessage: str | None = None
    mock: bool = False
    createdAt: str
    acceptedAt: str | None = None
    rejectedAt: str | None = None


class PromptImprovementList(Contract):
    items: list[PromptImprovement] = Field(default_factory=list)


class PromptAssistanceTotals(Contract):
    requestCount: int = 0
    acceptedCount: int = 0
    estimatedCostMicroUsd: int = 0
    estimatedCostUsd: str = "0.000000"
    usage: PromptUsageTelemetry = Field(default_factory=PromptUsageTelemetry)


class PromptAssistantCapabilities(Contract):
    available: bool
    model: str
    structuredOutputs: bool = True
    imageContext: bool = True
    defaultStyle: PromptImprovementStyle = PromptImprovementStyle.FAITHFUL
    maximumPromptLength: int = 4000
    maximumOutputLength: int = 4000
    contextMaximumEdge: int
    documentationVerifiedAt: str
    mock: bool
