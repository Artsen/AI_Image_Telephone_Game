import { z } from "zod";

export const runOriginSchema = z.enum([
  "uploadedImage",
  "textPrompt",
  "branch",
]);
export const generationOperationSchema = z.enum(["generate", "edit"]);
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
    kind: z.enum(["source", "generated"]),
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
export const stepSchema = z
  .object({
    id: z.string(),
    runId: z.string(),
    index: z.number().int(),
    status: z.enum(["queued", "running", "completed", "failed", "canceled"]),
    inputArtifactId: z.string().nullable(),
    outputArtifactId: z.string().nullable(),
    operation: generationOperationSchema.default("edit"),
    settings: generationSettingsSchema,
    model: z.string(),
    resolvedModel: z.string().nullable().default(null),
    size: z.string().default("auto"),
    quality: z.string().default("medium"),
    outputFormat: z.string().default("png"),
    promptSnapshot: z.string(),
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
    costBasis: z
      .enum(["providerUsage", "catalogEstimate", "mock", "unavailable"])
      .nullable()
      .default(null),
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
    status: z.enum([
      "draft",
      "queued",
      "running",
      "completed",
      "failed",
      "canceled",
    ]),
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
    steps: z.array(stepSchema),
    artifacts: z.array(artifactSchema),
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
export const frameReferenceSchema = z
  .object({
    artifactId: z.string(),
    runId: z.string(),
    runName: z.string(),
    lineageId: z.string(),
    stepIndex: z.number().int().nullable(),
    label: z.string(),
    kind: z.string(),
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
    runId: z.string(),
    kind: z.string(),
    status: z.enum(["queued", "running", "completed", "failed", "canceled"]),
    totalItems: z.number().int(),
    completedItems: z.number().int(),
    errorMessage: z.string().nullable(),
    cancelRequestedAt: z.iso.datetime().nullable(),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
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
    status: z.enum([
      "draft",
      "queued",
      "running",
      "completed",
      "failed",
      "canceled",
    ]),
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
    estimateBasis: z.enum([
      "providerUsage",
      "catalogEstimate",
      "mock",
      "unavailable",
    ]),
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
export const stopRunSchema = z
  .object({
    runId: z.string(),
    status: z.enum([
      "draft",
      "queued",
      "running",
      "completed",
      "failed",
      "canceled",
    ]),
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
    steps: z.array(stepSchema),
  })
  .strict();
export type Artifact = z.infer<typeof artifactSchema>;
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
