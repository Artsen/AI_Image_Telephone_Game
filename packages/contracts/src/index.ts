import { z } from "zod";

export const runOriginSchema = z.enum([
  "uploadedImage",
  "textPrompt",
  "branch",
]);
export const generationOperationSchema = z.enum(["generate", "edit"]);
export const runStatusValueSchema = z.enum([
  "draft",
  "queued",
  "running",
  "completed",
  "failed",
  "canceled",
  "awaitingSelection",
]);
export const stepStatusSchema = z.enum([
  "queued",
  "running",
  "completed",
  "failed",
  "canceled",
  "awaitingSelection",
]);
export const stepExecutionModeSchema = z.enum(["single", "candidateSet"]);
export const candidateBatchStatusSchema = z.enum([
  "queued",
  "running",
  "awaitingSelection",
  "resolved",
  "failed",
  "canceled",
]);
export const candidateStatusSchema = z.enum([
  "queued",
  "running",
  "completed",
  "failed",
  "canceled",
]);
export const costBasisSchema = z.enum([
  "providerUsage",
  "catalogEstimate",
  "mock",
  "unavailable",
  "candidateSet",
]);
export const phaseStatusSchema = z.enum([
  "planned",
  "active",
  "paused",
  "failed",
  "completed",
]);
export const promptPurposeSchema = z.enum([
  "initialGeneration",
  "iterationEdit",
]);
export const promptImprovementStyleSchema = z.enum([
  "faithful",
  "concise",
  "controlled",
  "creative",
]);
export const exportFormatSchema = z.enum([
  "mp4",
  "gif",
  "animatedWebp",
  "contactSheet",
  "sequenceZip",
]);
export const exportScopeSchema = z.enum(["run", "lineagePath"]);
export const fitModeSchema = z.enum(["contain", "cover", "stretch"]);
export const resolutionModeSchema = z.enum([
  "sourceMaximum",
  "preset",
  "custom",
]);
export const generationSettingsSchema = z
  .object({
    model: z.string().default("gpt-image-2"),
    quality: z.string().default("medium"),
    sizeMode: z.enum(["auto", "preset", "custom"]).default("auto"),
    size: z.string().default("auto"),
    width: z.number().int().nullable().default(null),
    height: z.number().int().nullable().default(null),
    outputFormat: z.enum(["png", "jpeg", "webp"]).default("png"),
    outputCompression: z
      .number()
      .int()
      .min(0)
      .max(100)
      .nullable()
      .default(null),
    background: z.string().default("auto"),
    moderation: z.string().default("auto"),
  })
  .strict()
  .default({
    model: "gpt-image-2",
    quality: "medium",
    sizeMode: "auto",
    size: "auto",
    width: null,
    height: null,
    outputFormat: "png",
    outputCompression: null,
    background: "auto",
    moderation: "auto",
  });

export const artifactSchema = z
  .object({
    id: z.string(),
    runId: z.string(),
    stepId: z.string().nullable(),
    kind: z.enum(["source", "generated", "candidate"]),
    displayName: z.string(),
    mediaType: z.string(),
    sizeBytes: z.number().int(),
    width: z.number().int(),
    height: z.number().int(),
    createdAt: z.iso.datetime(),
    url: z.string(),
    downloadUrl: z.string(),
  })
  .strict();
export const usageSchema = z
  .object({
    inputTextTokens: z.number().int().nullable(),
    cachedInputTextTokens: z.number().int().nullable(),
    inputImageTokens: z.number().int().nullable(),
    cachedInputImageTokens: z.number().int().nullable(),
    outputImageTokens: z.number().int().nullable(),
    totalTokens: z.number().int().nullable(),
  })
  .strict();
export const promptUsageSchema = z
  .object({
    inputTokens: z.number().int().nullable().default(null),
    cachedInputTokens: z.number().int().nullable().default(null),
    imageInputTokens: z.number().int().nullable().default(null),
    outputTokens: z.number().int().nullable().default(null),
    reasoningTokens: z.number().int().nullable().default(null),
    totalTokens: z.number().int().nullable().default(null),
  })
  .strict();
export const runPhaseSchema = z
  .object({
    id: z.string(),
    runId: z.string(),
    ordinal: z.number().int().positive(),
    name: z.string(),
    prompt: z.string(),
    requestedSteps: z.number().int().positive(),
    startStepIndex: z.number().int().positive(),
    endStepIndex: z.number().int().positive(),
    completedSteps: z.number().int().nonnegative().default(0),
    status: phaseStatusSchema,
    revision: z.number().int().positive().default(1),
    estimatedCostMicroUsd: z.number().int().nullable().default(null),
    estimatedCostUsd: z.string().nullable().default(null),
    observedCostMicroUsd: z.number().int().default(0),
    observedCostUsd: z.string().default("0.000000"),
    attempts: z.number().int().default(0),
    retries: z.number().int().default(0),
    generationLatencyMs: z.number().int().default(0),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
  })
  .strict();
export const attemptSchema = z
  .object({
    id: z.string(),
    stepId: z.string(),
    attemptNumber: z.number().int().positive(),
    status: z.enum(["running", "succeeded", "failed", "retrying"]),
    startedAt: z.iso.datetime(),
    completedAt: z.iso.datetime().nullable(),
    latencyMs: z.number().int().nullable(),
    providerRequestId: z.string().nullable(),
    providerStatusCode: z.number().int().nullable(),
    errorCode: z.string().nullable(),
    errorMessage: z.string().nullable(),
    retryDelayMs: z.number().int().nullable(),
    retryReason: z.string().nullable(),
  })
  .strict();
export const candidateAttemptSchema = z
  .object({
    id: z.string(),
    candidateId: z.string(),
    attemptNumber: z.number().int().positive(),
    status: z.enum(["running", "succeeded", "failed", "retrying"]),
    startedAt: z.iso.datetime(),
    completedAt: z.iso.datetime().nullable(),
    latencyMs: z.number().int().nullable(),
    providerRequestId: z.string().nullable(),
    providerStatusCode: z.number().int().nullable(),
    errorCode: z.string().nullable(),
    errorMessage: z.string().nullable(),
    retryDelayMs: z.number().int().nullable(),
    retryReason: z.string().nullable(),
  })
  .strict();
export const candidateSchema = z
  .object({
    id: z.string(),
    batchId: z.string(),
    ordinal: z.number().int().min(1).max(4),
    status: candidateStatusSchema,
    artifactId: z.string().nullable(),
    artifact: artifactSchema.nullable(),
    latencyMs: z.number().int().nullable(),
    retryCount: z.number().int().nonnegative(),
    providerRequestId: z.string().nullable(),
    resolvedModel: z.string().nullable(),
    usage: usageSchema,
    estimatedCostMicroUsd: z.number().int().nullable(),
    estimatedCostUsd: z.string().nullable(),
    costBasis: costBasisSchema.nullable(),
    pricingVersion: z.string().nullable(),
    costComplete: z.boolean(),
    errorCode: z.string().nullable(),
    errorMessage: z.string().nullable(),
    attempts: z.array(candidateAttemptSchema),
    branchCount: z.number().int().nonnegative(),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
    selectedAt: z.iso.datetime().nullable(),
  })
  .strict();
export const candidateBatchSchema = z
  .object({
    id: z.string(),
    runId: z.string(),
    phaseId: z.string(),
    targetStepId: z.string(),
    targetStepIndex: z.number().int().positive(),
    phaseStepIndex: z.number().int().positive(),
    sourceArtifactId: z.string(),
    sourceRunNameSnapshot: z.string(),
    sourceFrameLabel: z.string(),
    sourceWidth: z.number().int().positive(),
    sourceHeight: z.number().int().positive(),
    sourceMediaType: z.string(),
    lineageIdSnapshot: z.string(),
    phaseNameSnapshot: z.string(),
    phaseOrdinalSnapshot: z.number().int().positive(),
    operation: generationOperationSchema,
    promptSnapshot: z.string(),
    settings: generationSettingsSchema,
    settingsSchemaVersion: z.string(),
    model: z.string(),
    candidateCount: z.number().int().min(2).max(4),
    status: candidateBatchStatusSchema,
    selectedCandidateId: z.string().nullable(),
    completedCandidates: z.number().int().nonnegative(),
    failedCandidates: z.number().int().nonnegative(),
    estimatedCostMicroUsd: z.number().int().nullable(),
    estimatedCostUsd: z.string().nullable(),
    observedCostMicroUsd: z.number().int().nonnegative(),
    observedCostUsd: z.string(),
    pricingVersion: z.string().nullable(),
    previousRunStatus: runStatusValueSchema,
    cancelRequestedAt: z.iso.datetime().nullable(),
    candidates: z.array(candidateSchema),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    readyAt: z.iso.datetime().nullable(),
    resolvedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
    errorCode: z.string().nullable(),
    errorMessage: z.string().nullable(),
  })
  .strict();
export const stepSchema = z
  .object({
    id: z.string(),
    runId: z.string(),
    index: z.number().int(),
    status: stepStatusSchema,
    inputArtifactId: z.string().nullable(),
    outputArtifactId: z.string().nullable(),
    operation: generationOperationSchema.default("edit"),
    executionMode: stepExecutionModeSchema.default("single"),
    candidateBatchId: z.string().nullable().default(null),
    settings: generationSettingsSchema,
    model: z.string(),
    resolvedModel: z.string().nullable().default(null),
    size: z.string().default("auto"),
    quality: z.string().default("medium"),
    outputFormat: z.string().default("png"),
    promptSnapshot: z.string(),
    phaseId: z.string().nullable().default(null),
    phaseStepIndex: z.number().int().nullable().default(null),
    phaseNameSnapshot: z.string().nullable().default(null),
    phaseOrdinalSnapshot: z.number().int().nullable().default(null),
    latencyMs: z.number().int().nullable(),
    retryCount: z.number().int(),
    errorCode: z.string().nullable(),
    errorMessage: z.string().nullable(),
    providerRequestId: z.string().nullable().default(null),
    usage: usageSchema.default({
      inputTextTokens: null,
      cachedInputTextTokens: null,
      inputImageTokens: null,
      cachedInputImageTokens: null,
      outputImageTokens: null,
      totalTokens: null,
    }),
    estimatedCostMicroUsd: z.number().int().nullable().default(null),
    estimatedCostUsd: z.string().nullable().default(null),
    costBasis: costBasisSchema.nullable().default(null),
    pricingVersion: z.string().nullable().default(null),
    costComplete: z.boolean().default(false),
    attempts: z.array(attemptSchema).default([]),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
  })
  .strict();
export const runSchema = z
  .object({
    id: z.string(),
    name: z.string(),
    status: runStatusValueSchema,
    sourceFileName: z.string().nullable(),
    sourceArtifactId: z.string().nullable(),
    originType: runOriginSchema.default("uploadedImage"),
    lineageId: z.string().default(""),
    parentRunId: z.string().nullable().default(null),
    branchSourceArtifactId: z.string().nullable().default(null),
    branchSourceRunIdSnapshot: z.string().nullable().default(null),
    branchSourceRunNameSnapshot: z.string().nullable().default(null),
    branchSourceStepIndex: z.number().int().nullable().default(null),
    branchSourceFrameLabel: z.string().nullable().default(null),
    candidateBatchIdSnapshot: z.string().nullable().default(null),
    candidateIdSnapshot: z.string().nullable().default(null),
    candidateOrdinalSnapshot: z.number().int().nullable().default(null),
    candidateSourceLabel: z.string().nullable().default(null),
    branchedAt: z.iso.datetime().nullable().default(null),
    prompt: z.string(),
    initialPrompt: z.string().nullable().default(null),
    iterationPrompt: z.string().default(""),
    settings: generationSettingsSchema,
    model: z.string(),
    resolvedModel: z.string().nullable().default(null),
    size: z.string().default("auto"),
    quality: z.string().default("medium"),
    outputFormat: z.string().default("png"),
    pricingVersion: z.string().nullable().default(null),
    requestedIterations: z.number().int(),
    completedIterations: z.number().int(),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
    totalLatencyMs: z.number().int().nullable(),
    estimatedCostMicroUsd: z.number().int().default(0),
    estimatedCostUsd: z.string().default("0.000000"),
    estimatedBudgetMicroUsd: z.number().int().nullable().default(null),
    estimatedBudgetUsd: z.string().nullable().default(null),
    stopRequestedAt: z.iso.datetime().nullable().default(null),
    stopReason: z.string().nullable().default(null),
    stoppedAt: z.iso.datetime().nullable().default(null),
    sourceArtifact: artifactSchema.nullable(),
    phases: z.array(runPhaseSchema).default([]),
    steps: z.array(stepSchema),
    artifacts: z.array(artifactSchema),
    candidateBatches: z.array(candidateBatchSchema).default([]),
  })
  .strict();
export const modelSchema = z
  .object({
    id: z.string(),
    label: z.string(),
    deprecated: z.boolean(),
    supportsEditing: z.boolean(),
    supportsMask: z.boolean(),
    supportsPartialImages: z.boolean(),
    supportedSizes: z.array(z.string()),
    supportedQualities: z.array(z.string()),
    supportedFormats: z.array(z.string()),
    operations: z
      .array(generationOperationSchema)
      .default(["generate", "edit"]),
    qualities: z.array(z.string()).default([]),
    sizeModes: z
      .array(z.enum(["auto", "preset", "custom"]))
      .default(["auto", "preset"]),
    sizePresets: z.array(z.string()).default([]),
    customSize: z.record(z.string(), z.number().int()).default({}),
    outputFormats: z.array(z.string()).default([]),
    compressionFormats: z.array(z.string()).default([]),
    backgrounds: z.array(z.string()).default(["auto"]),
    moderationLevels: z.array(z.string()).default(["auto"]),
    moderationOperations: z
      .array(generationOperationSchema)
      .default(["generate"]),
    supportsTransparency: z.boolean().default(false),
    supportsInputFidelity: z.boolean().default(false),
    maxOutputs: z.number().int().default(1),
    verifiedAt: z.string().default(""),
  })
  .strict();
export const configSchema = z
  .object({
    apiVersion: z.string(),
    defaultModel: z.string(),
    models: z.array(modelSchema),
    apiKeyConfigured: z.boolean(),
    mockGeneration: z.boolean(),
    maxUploadBytes: z.number().int(),
    supportedMediaTypes: z.array(z.string()),
    promptAssistant: z
      .object({
        available: z.boolean(),
        model: z.string(),
        structuredOutputs: z.boolean(),
        imageContext: z.boolean(),
        defaultStyle: promptImprovementStyleSchema,
        maximumPromptLength: z.number().int(),
        maximumOutputLength: z.number().int(),
        contextMaximumEdge: z.number().int(),
        documentationVerifiedAt: z.string(),
        mock: z.boolean(),
      })
      .strict()
      .default({
        available: false,
        model: "gpt-5.6-luna",
        structuredOutputs: true,
        imageContext: true,
        defaultStyle: "faithful",
        maximumPromptLength: 4000,
        maximumOutputLength: 4000,
        contextMaximumEdge: 512,
        documentationVerifiedAt: "2026-08-03",
        mock: false,
      }),
    candidateSets: z
      .object({
        available: z.boolean(),
        minimumCandidateCount: z.number().int().min(2),
        maximumCandidateCount: z.number().int().max(4),
        workerCount: z.number().int().positive(),
        supportedOperations: z.array(generationOperationSchema),
        mockVariation: z.boolean(),
        documentationVerifiedAt: z.string(),
      })
      .strict()
      .default({
        available: false,
        minimumCandidateCount: 2,
        maximumCandidateCount: 4,
        workerCount: 1,
        supportedOperations: ["edit"],
        mockVariation: false,
        documentationVerifiedAt: "2026-08-03",
      }),
  })
  .strict();
export const errorSchema = z
  .object({
    error: z
      .object({
        code: z.string(),
        message: z.string(),
        requestId: z.string(),
        details: z
          .array(z.record(z.string(), z.unknown()))
          .nullable()
          .optional(),
      })
      .strict(),
  })
  .strict();
export const runListSchema = z.array(runSchema);
export const candidateBatchListSchema = z.array(candidateBatchSchema);
export const candidateFrameListSchema = z.array(
  z.lazy(() => frameReferenceSchema),
);
export const selectCandidateResponseSchema = z
  .object({
    candidateBatch: candidateBatchSchema,
    step: stepSchema,
    run: runSchema,
    generationQueued: z.boolean(),
  })
  .strict();
export const frameReferenceSchema = z
  .object({
    artifactId: z.string(),
    runId: z.string(),
    runName: z.string(),
    lineageId: z.string(),
    stepIndex: z.number().int().nullable(),
    label: z.string(),
    kind: z.string(),
    operation: generationOperationSchema.nullable().default(null),
    promptSnapshot: z.string().nullable().default(null),
    originType: runOriginSchema.default("uploadedImage"),
    mediaType: z.string().default("image/png"),
    branchBoundaryBefore: z.boolean().default(false),
    branchBoundaryLabel: z.string().nullable().default(null),
    phaseId: z.string().nullable().default(null),
    phaseName: z.string().nullable().default(null),
    phaseOrdinal: z.number().int().nullable().default(null),
    phaseStepIndex: z.number().int().nullable().default(null),
    phaseBoundaryBefore: z.boolean().default(false),
    candidateBatchId: z.string().nullable().optional(),
    candidateId: z.string().nullable().optional(),
    candidateOrdinal: z.number().int().nullable().optional(),
    candidateSelected: z.boolean().optional(),
    candidateCommitted: z.boolean().optional(),
    url: z.string(),
    width: z.number().int(),
    height: z.number().int(),
    createdAt: z.iso.datetime(),
  })
  .strict();
export const sequenceProjectionSchema = z
  .object({
    scope: z.string(),
    frames: z.array(frameReferenceSchema),
    boundaries: z.array(
      z
        .object({
          afterFrameIndex: z.number().int(),
          childRunId: z.string(),
          childRunName: z.string(),
          sourceLabel: z.string(),
        })
        .strict(),
    ),
    phaseBoundaries: z
      .array(
        z
          .object({
            beforeFrameIndex: z.number().int(),
            phaseId: z.string(),
            phaseName: z.string(),
            phaseOrdinal: z.number().int(),
          })
          .strict(),
      )
      .default([]),
    complete: z.boolean(),
    warnings: z.array(z.string()),
    originType: runOriginSchema.default("uploadedImage"),
    firstOperation: generationOperationSchema.default("edit"),
    includesSourceFrame: z.boolean().default(true),
    generatedFrameCount: z.number().int().default(0),
    driftBaseline: z.enum(["source", "firstGeneratedFrame"]).default("source"),
  })
  .strict();
export const lineageRunSchema = z
  .object({
    id: z.string(),
    name: z.string(),
    status: runSchema.shape.status,
    lineageId: z.string(),
    parentRunId: z.string().nullable(),
    branchSourceStepIndex: z.number().int().nullable(),
    branchSourceFrameLabel: z.string().nullable(),
    branchSourceRunNameSnapshot: z.string().nullable(),
    createdAt: z.iso.datetime(),
    completedIterations: z.number().int(),
    requestedIterations: z.number().int(),
    originType: runOriginSchema.default("uploadedImage"),
    initialPrompt: z.string().nullable().default(null),
    iterationPrompt: z.string().default(""),
  })
  .strict();
export const lineageSchema = z
  .object({ id: z.string(), runs: z.array(lineageRunSchema) })
  .strict();
export const comparisonSchema = z
  .object({
    id: z.string(),
    artifactAId: z.string(),
    artifactBId: z.string(),
    metrics: z
      .object({
        ssim: z.number(),
        pHashDistance: z.number().int(),
        pHashNormalized: z.number(),
        colorDistance: z.number(),
        edgeSimilarity: z.number(),
        meanAbsoluteDifference: z.number(),
        driftIndex: z.number(),
      })
      .strict(),
    metricVersion: z.string(),
    normalizationVersion: z.string(),
    normalizedWidth: z.number().int(),
    normalizedHeight: z.number().int(),
    createdAt: z.iso.datetime(),
    cached: z.boolean(),
  })
  .strict();
export const localJobSchema = z
  .object({
    id: z.string(),
    runId: z.string().nullable().default(null),
    lineageId: z.string().nullable().default(null),
    exportId: z.string().nullable().default(null),
    kind: z.enum(["driftAnalysis", "mediaExport"]),
    status: z.enum(["queued", "running", "completed", "failed", "canceled"]),
    totalItems: z.number().int(),
    completedItems: z.number().int(),
    progressPercent: z.number().int().min(0).max(100).default(0),
    stage: z.string().default("queued"),
    message: z.string().nullable().default(null),
    errorCode: z.string().nullable().default(null),
    errorMessage: z.string().nullable(),
    cancelRequestedAt: z.iso.datetime().nullable(),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
  })
  .strict();

const exportBaseShape = {
  sequenceScope: exportScopeSchema.default("run"),
  startFrameIndex: z.number().int().min(0).max(50).default(0),
  endFrameIndex: z.number().int().min(0).max(50).nullable().default(null),
  resolutionMode: resolutionModeSchema.default("preset"),
  width: z.number().int().min(64).max(3840).nullable().default(1280),
  height: z.number().int().min(64).max(3840).nullable().default(720),
  fitMode: fitModeSchema.default("contain"),
  backgroundColor: z
    .string()
    .regex(/^#[0-9a-fA-F]{6}$/)
    .default("#111111"),
  frameDurationMs: z.number().int().min(100).max(10000).default(500),
  firstFrameHoldMs: z.number().int().min(0).max(30000).default(0),
  lastFrameHoldMs: z.number().int().min(0).max(30000).default(0),
  includeFrameLabels: z.boolean().default(true),
  includeBranchLabels: z.boolean().default(true),
  includePhaseLabels: z.boolean().default(false),
  includePromptCaptions: z.boolean().default(false),
  promptCaptionMaxCharacters: z.number().int().min(20).max(500).default(160),
  outputName: z.string().min(1).max(120).default("image-telephone-export"),
};
export const mp4ExportSettingsSchema = z
  .object({
    ...exportBaseShape,
    format: z.literal("mp4"),
    qualityPreset: z.enum(["high", "balanced", "small"]).default("balanced"),
  })
  .strict();
export const gifExportSettingsSchema = z
  .object({
    ...exportBaseShape,
    format: z.literal("gif"),
    loopCount: z.number().int().min(0).max(100).default(0),
    dithering: z.boolean().default(true),
    optimizeColors: z.boolean().default(true),
  })
  .strict();
export const animatedWebpExportSettingsSchema = z
  .object({
    ...exportBaseShape,
    format: z.literal("animatedWebp"),
    loopCount: z.number().int().min(0).max(100).default(0),
    quality: z.number().int().min(0).max(100).default(80),
    lossless: z.boolean().default(false),
    effort: z.enum(["fast", "balanced", "best"]).default("balanced"),
  })
  .strict();
export const contactSheetExportSettingsSchema = z
  .object({
    ...exportBaseShape,
    format: z.literal("contactSheet"),
    outputFormat: z.enum(["png", "jpeg"]).default("png"),
    columns: z.number().int().min(2).max(8).default(4),
    cellWidth: z.number().int().min(96).max(1024).default(320),
    padding: z.number().int().min(0).max(64).default(16),
    header: z.boolean().default(true),
    includePromptExcerpts: z.boolean().default(false),
  })
  .strict();
export const sequenceZipExportSettingsSchema = z
  .object({
    ...exportBaseShape,
    format: z.literal("sequenceZip"),
    frameMode: z.enum(["original", "rendered"]).default("original"),
    includeJsonManifest: z.boolean().default(true),
    includeCsvManifest: z.boolean().default(true),
    includeTelemetrySummary: z.boolean().default(false),
    includeContactSheet: z.boolean().default(false),
  })
  .strict();
export const exportSettingsSchema = z.discriminatedUnion("format", [
  mp4ExportSettingsSchema,
  gifExportSettingsSchema,
  animatedWebpExportSettingsSchema,
  contactSheetExportSettingsSchema,
  sequenceZipExportSettingsSchema,
]);
export const exportFrameSchema = z
  .object({
    exportId: z.string(),
    ordinal: z.number().int(),
    artifactId: z.string().nullable(),
    artifactIdSnapshot: z.string(),
    runIdSnapshot: z.string(),
    runNameSnapshot: z.string(),
    lineageId: z.string(),
    stepIndex: z.number().int().nullable(),
    label: z.string(),
    kind: z.string(),
    operation: generationOperationSchema.nullable(),
    promptSnapshot: z.string().nullable(),
    width: z.number().int(),
    height: z.number().int(),
    mediaType: z.string(),
    branchBoundaryBefore: z.boolean(),
    branchBoundaryLabel: z.string().nullable(),
    phaseIdSnapshot: z.string().nullable().default(null),
    phaseNameSnapshot: z.string().nullable().default(null),
    phaseOrdinalSnapshot: z.number().int().nullable().default(null),
    phaseStepIndex: z.number().int().nullable().default(null),
    phaseBoundaryBefore: z.boolean().default(false),
    candidateBatchIdSnapshot: z.string().nullable().default(null),
    candidateIdSnapshot: z.string().nullable().default(null),
    candidateOrdinalSnapshot: z.number().int().nullable().default(null),
    candidateCountSnapshot: z.number().int().nullable().default(null),
    createdAt: z.iso.datetime(),
  })
  .strict();
export const exportArtifactSchema = z
  .object({
    id: z.string(),
    exportId: z.string(),
    fileName: z.string(),
    mediaType: z.string(),
    sizeBytes: z.number().int(),
    width: z.number().int().nullable(),
    height: z.number().int().nullable(),
    durationMs: z.number().int().nullable(),
    frameCount: z.number().int(),
    codec: z.string().nullable(),
    createdAt: z.iso.datetime(),
    downloadUrl: z.string(),
    previewUrl: z.string().nullable(),
  })
  .strict();
export const mediaExportSchema = z
  .object({
    id: z.string(),
    sourceRunId: z.string().nullable(),
    lineageId: z.string(),
    sourceRunNameSnapshot: z.string(),
    sourceLineageNameSnapshot: z.string().nullable(),
    scope: exportScopeSchema,
    format: exportFormatSchema,
    status: z.enum(["queued", "running", "completed", "failed", "canceled"]),
    settings: exportSettingsSchema,
    settingsSchemaVersion: z.string(),
    sequenceProjectionVersion: z.string(),
    frameCount: z.number().int(),
    durationMs: z.number().int().nullable(),
    width: z.number().int().nullable(),
    height: z.number().int().nullable(),
    codec: z.string().nullable(),
    renderTimeMs: z.number().int().nullable().default(null),
    encodeTimeMs: z.number().int().nullable().default(null),
    errorCode: z.string().nullable(),
    errorMessage: z.string().nullable(),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
    frames: z.array(exportFrameSchema),
    artifact: exportArtifactSchema.nullable(),
    job: localJobSchema.nullable(),
    retryAvailable: z.boolean(),
  })
  .strict();
export const mediaExportListSchema = z.array(mediaExportSchema);
export const exportCapabilitiesSchema = z
  .object({
    supportedFormats: z.array(exportFormatSchema),
    formats: z.array(
      z
        .object({
          format: exportFormatSchema,
          available: z.boolean(),
          reason: z.string().nullable(),
          maxFrames: z.number().int(),
          maxPixelCount: z.number().int(),
          maxDurationMs: z.number().int().nullable(),
        })
        .strict(),
    ),
    mp4Available: z.boolean(),
    gifAvailable: z.boolean(),
    animatedWebpAvailable: z.boolean(),
    contactSheetAvailable: z.boolean(),
    sequenceZipAvailable: z.boolean(),
    ffmpegVersion: z.string().nullable(),
    h264Encoder: z.string().nullable(),
    ffprobeAvailable: z.boolean(),
    pillowAnimatedWebpSupport: z.boolean(),
    presets: z.record(z.string(), z.array(z.number().int()).length(2)),
    defaults: z
      .object({
        width: z.number().int(),
        height: z.number().int(),
        fitMode: fitModeSchema,
        backgroundColor: z.string(),
        frameDurationMs: z.number().int(),
      })
      .strict(),
    warnings: z.array(z.string()),
    capabilityVersion: z.string(),
    documentationVerifiedAt: z.string(),
  })
  .strict();
export const exportDeleteSchema = z
  .object({
    exportId: z.string(),
    deleted: z.literal(true),
    deletedFiles: z.number().int(),
    cleanupPending: z.boolean(),
  })
  .strict();
export const driftSeriesSchema = z
  .object({
    runId: z.string(),
    sequence: sequenceProjectionSchema,
    points: z.array(
      z
        .object({
          frame: frameReferenceSchema,
          previous: comparisonSchema.nullable(),
          source: comparisonSchema.nullable(),
          baseline: comparisonSchema.nullable().default(null),
        })
        .strict(),
    ),
    job: localJobSchema.nullable(),
  })
  .strict();
export const runStatusSchema = z
  .object({
    runId: z.string(),
    status: runStatusValueSchema,
    currentStep: z.number().int().nullable(),
    requestedIterations: z.number().int().positive(),
    completedIterations: z.number().int().nonnegative(),
    progressPercent: z.number().int().min(0).max(100),
    elapsedMs: z.number().int().nonnegative(),
  })
  .strict();
export const deleteRunSchema = z
  .object({
    runId: z.string(),
    deleted: z.literal(true),
    deletedFiles: z.number().int().nonnegative(),
    cleanupPending: z.boolean(),
  })
  .strict();
export const costEstimateSchema = z
  .object({
    pricingVersion: z.string(),
    currency: z.string(),
    iterations: z.number().int(),
    perStepEstimateMicroUsd: z.number().int().nullable(),
    perStepEstimateUsd: z.string().nullable(),
    totalEstimateMicroUsd: z.number().int().nullable(),
    totalEstimateUsd: z.string().nullable(),
    minimumEstimateMicroUsd: z.number().int(),
    minimumEstimateUsd: z.string(),
    maximumEstimateMicroUsd: z.number().int(),
    maximumEstimateUsd: z.string(),
    newEstimatedTotalMicroUsd: z.number().int(),
    newEstimatedTotalUsd: z.string(),
    estimateBasis: costBasisSchema,
    includesInputTokenEstimate: z.boolean(),
    assumptions: z.array(z.string()),
    warning: z.string(),
    catalog: z
      .object({
        provider: z.string(),
        model: z.string(),
        version: z.string(),
        currency: z.string(),
        effectiveDate: z.string(),
        verifiedAt: z.string(),
        sourceNote: z.string(),
      })
      .strict(),
  })
  .strict();
export const candidateEstimateSchema = z
  .object({
    runId: z.string(),
    candidateCount: z.number().int().min(2).max(4),
    perCandidateMinimumMicroUsd: z.number().int(),
    perCandidateMinimumUsd: z.string(),
    perCandidateMaximumMicroUsd: z.number().int(),
    perCandidateMaximumUsd: z.string(),
    batchMinimumMicroUsd: z.number().int(),
    batchMinimumUsd: z.string(),
    batchMaximumMicroUsd: z.number().int(),
    batchMaximumUsd: z.string(),
    remainingPhaseMaximumMicroUsd: z.number().int(),
    remainingPhaseMaximumUsd: z.string(),
    projectedRunTotalMicroUsd: z.number().int(),
    projectedRunTotalUsd: z.string(),
    currentCostMicroUsd: z.number().int(),
    currentCostUsd: z.string(),
    budgetRemainingMicroUsd: z.number().int().nullable(),
    budgetRemainingUsd: z.string().nullable(),
    pricingVersion: z.string(),
    assumptions: z.array(z.string()),
    warning: z.string(),
  })
  .strict();
export const stopRunSchema = z
  .object({
    runId: z.string(),
    status: runStatusValueSchema,
    stopRequestedAt: z.iso.datetime().nullable(),
    stopReason: z.string(),
    message: z.string(),
  })
  .strict();
export const retryStepSchema = z
  .object({
    runId: z.string(),
    stepIndex: z.number().int(),
    status: z.literal("queued"),
    attemptNumber: z.number().int(),
  })
  .strict();
export const runTelemetrySchema = z
  .object({
    runId: z.string(),
    runName: z.string(),
    status: runSchema.shape.status,
    model: z.string(),
    resolvedModel: z.string().nullable(),
    size: z.string(),
    quality: z.string(),
    outputFormat: z.string(),
    originType: runOriginSchema.default("uploadedImage"),
    initialPrompt: z.string().nullable().default(null),
    iterationPrompt: z.string().default(""),
    settings: generationSettingsSchema,
    generateOperations: z.number().int().default(0),
    editOperations: z.number().int().default(0),
    requestedIterations: z.number().int(),
    completedIterations: z.number().int(),
    failedLogicalIterations: z.number().int(),
    totalAttempts: z.number().int(),
    totalRetries: z.number().int(),
    totalGenerationLatencyMs: z.number().int(),
    wallClockElapsedMs: z.number().int(),
    estimatedTotalCostMicroUsd: z.number().int(),
    estimatedTotalCostUsd: z.string(),
    estimatedAverageCostMicroUsd: z.number().int().nullable(),
    estimatedAverageCostUsd: z.string().nullable(),
    estimatedBudgetMicroUsd: z.number().int().nullable(),
    estimatedBudgetUsd: z.string().nullable(),
    remainingEstimatedBudgetMicroUsd: z.number().int().nullable(),
    remainingEstimatedBudgetUsd: z.string().nullable(),
    pricingVersion: z.string().nullable(),
    costComplete: z.boolean(),
    usage: usageSchema,
    stopReason: z.string().nullable(),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    stoppedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
    phaseCount: z.number().int().default(0),
    currentPhase: runPhaseSchema.nullable().default(null),
    completedPhases: z.number().int().default(0),
    plannedPhases: z.number().int().default(0),
    phases: z.array(runPhaseSchema).default([]),
    promptAssistance: z
      .object({
        requestCount: z.number().int(),
        acceptedCount: z.number().int(),
        estimatedCostMicroUsd: z.number().int(),
        estimatedCostUsd: z.string(),
        usage: promptUsageSchema,
      })
      .strict()
      .default({
        requestCount: 0,
        acceptedCount: 0,
        estimatedCostMicroUsd: 0,
        estimatedCostUsd: "0.000000",
        usage: {
          inputTokens: null,
          cachedInputTokens: null,
          imageInputTokens: null,
          outputTokens: null,
          reasoningTokens: null,
          totalTokens: null,
        },
      }),
    steps: z.array(stepSchema),
    candidateBatchCount: z.number().int().nonnegative().default(0),
    activeCandidateBatch: candidateBatchSchema.nullable().default(null),
    candidateProviderRequests: z.number().int().nonnegative().default(0),
    candidateTotalCostMicroUsd: z.number().int().nonnegative().default(0),
    candidateTotalCostUsd: z.string().default("0.000000"),
    candidateRetryTotal: z.number().int().nonnegative().default(0),
    candidateBranchCount: z.number().int().nonnegative().default(0),
    candidateBatches: z.array(candidateBatchSchema).default([]),
  })
  .strict();
export const promptImprovementResultSchema = z
  .object({
    improvedPrompt: z.string(),
    summary: z.string(),
    preservedIntent: z.array(z.string()),
    assumptions: z.array(z.string()),
    warnings: z.array(z.string()),
  })
  .strict();
export const promptImprovementSchema = z
  .object({
    id: z.string(),
    runId: z.string().nullable(),
    phaseId: z.string().nullable(),
    purpose: promptPurposeSchema,
    style: promptImprovementStyleSchema,
    originalPrompt: z.string(),
    improvedPrompt: z.string().nullable(),
    acceptedPrompt: z.string().nullable(),
    result: promptImprovementResultSchema.nullable(),
    contextArtifactId: z.string().nullable(),
    includedImageContext: z.boolean(),
    model: z.string(),
    resolvedModel: z.string().nullable(),
    templateVersion: z.string(),
    providerRequestId: z.string().nullable(),
    usage: promptUsageSchema,
    estimatedCostMicroUsd: z.number().int().nullable(),
    estimatedCostUsd: z.string().nullable(),
    pricingVersion: z.string(),
    latencyMs: z.number().int().nullable(),
    retryCount: z.number().int(),
    status: z.enum(["succeeded", "refused", "failed"]),
    disposition: z.enum([
      "pending",
      "accepted",
      "acceptedEdited",
      "rejected",
      "unused",
    ]),
    refusalMessage: z.string().nullable(),
    errorCode: z.string().nullable(),
    errorMessage: z.string().nullable(),
    mock: z.boolean(),
    createdAt: z.iso.datetime(),
    acceptedAt: z.iso.datetime().nullable(),
    rejectedAt: z.iso.datetime().nullable(),
  })
  .strict();
export const promptImprovementListSchema = z
  .object({ items: z.array(promptImprovementSchema) })
  .strict();
export type Artifact = z.infer<typeof artifactSchema>;
export type CandidateAttempt = z.infer<typeof candidateAttemptSchema>;
export type Candidate = z.infer<typeof candidateSchema>;
export type CandidateBatch = z.infer<typeof candidateBatchSchema>;
export type CandidateEstimate = z.infer<typeof candidateEstimateSchema>;
export type SelectCandidateResponse = z.infer<
  typeof selectCandidateResponseSchema
>;
export type CandidateBatchStatus = z.infer<typeof candidateBatchStatusSchema>;
export type CandidateStatus = z.infer<typeof candidateStatusSchema>;
export type StepExecutionMode = z.infer<typeof stepExecutionModeSchema>;
export type RunPhase = z.infer<typeof runPhaseSchema>;
export type PhaseStatus = z.infer<typeof phaseStatusSchema>;
export type PromptPurpose = z.infer<typeof promptPurposeSchema>;
export type PromptImprovementStyle = z.infer<
  typeof promptImprovementStyleSchema
>;
export type PromptImprovement = z.infer<typeof promptImprovementSchema>;
export type RunOriginType = z.infer<typeof runOriginSchema>;
export type GenerationOperation = z.infer<typeof generationOperationSchema>;
export type ImageGenerationSettings = z.infer<typeof generationSettingsSchema>;
export type Run = z.infer<typeof runSchema>;
export type FrameReference = z.infer<typeof frameReferenceSchema>;
export type SequenceProjection = z.infer<typeof sequenceProjectionSchema>;
export type Lineage = z.infer<typeof lineageSchema>;
export type Comparison = z.infer<typeof comparisonSchema>;
export type LocalJob = z.infer<typeof localJobSchema>;
export type DriftSeries = z.infer<typeof driftSeriesSchema>;
export type RuntimeConfig = z.infer<typeof configSchema>;
export type RunStatusDetails = z.infer<typeof runStatusSchema>;
export type DeleteRunResult = z.infer<typeof deleteRunSchema>;
export type CostEstimate = z.infer<typeof costEstimateSchema>;
export type RunTelemetry = z.infer<typeof runTelemetrySchema>;
export type ExportFormat = z.infer<typeof exportFormatSchema>;
export type ExportSettings = z.infer<typeof exportSettingsSchema>;
export type MediaExport = z.infer<typeof mediaExportSchema>;
export type ExportCapabilities = z.infer<typeof exportCapabilitiesSchema>;
