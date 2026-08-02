import { z } from "zod";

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
export const stepSchema = z
  .object({
    id: z.string(),
    runId: z.string(),
    index: z.number().int(),
    status: z.enum(["queued", "running", "completed", "failed", "canceled"]),
    inputArtifactId: z.string(),
    outputArtifactId: z.string().nullable(),
    model: z.string(),
    promptSnapshot: z.string(),
    latencyMs: z.number().int().nullable(),
    retryCount: z.number().int(),
    errorCode: z.string().nullable(),
    errorMessage: z.string().nullable(),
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
    sourceFileName: z.string(),
    sourceArtifactId: z.string(),
    prompt: z.string(),
    model: z.string(),
    requestedIterations: z.number().int(),
    completedIterations: z.number().int(),
    createdAt: z.iso.datetime(),
    startedAt: z.iso.datetime().nullable(),
    completedAt: z.iso.datetime().nullable(),
    totalLatencyMs: z.number().int().nullable(),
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
export type Artifact = z.infer<typeof artifactSchema>;
export type Run = z.infer<typeof runSchema>;
export type RuntimeConfig = z.infer<typeof configSchema>;
export type RunStatusDetails = z.infer<typeof runStatusSchema>;
export type DeleteRunResult = z.infer<typeof deleteRunSchema>;
