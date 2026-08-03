import {
  configSchema,
  comparisonSchema,
  candidateBatchListSchema,
  candidateBatchSchema,
  candidateEstimateSchema,
  costEstimateSchema,
  deleteRunSchema,
  errorSchema,
  driftSeriesSchema,
  exportCapabilitiesSchema,
  exportDeleteSchema,
  mediaExportListSchema,
  mediaExportSchema,
  promptImprovementListSchema,
  promptImprovementSchema,
  runPhaseSchema,
  lineageSchema,
  localJobSchema,
  runListSchema,
  runSchema,
  runTelemetrySchema,
  selectCandidateResponseSchema,
  sequenceProjectionSchema,
  retryStepSchema,
  stopRunSchema,
  type Run,
  type DeleteRunResult,
  type RuntimeConfig,
  type CostEstimate,
  type RunTelemetry,
  type Comparison,
  type DriftSeries,
  type Lineage,
  type LocalJob,
  type SequenceProjection,
  type ImageGenerationSettings,
  type ExportCapabilities,
  type ExportSettings,
  type MediaExport,
  type PromptImprovement,
  type PromptImprovementStyle,
  type PromptPurpose,
  type RunPhase,
  type CandidateBatch,
  type CandidateEstimate,
  type SelectCandidateResponse,
} from "@image-telephone/contracts";
import { z } from "zod";

async function parse<T>(response: Response, schema: z.ZodType<T>): Promise<T> {
  const payload: unknown = await response.json();
  if (!response.ok) {
    const error = errorSchema.safeParse(payload);
    throw new Error(
      error.success
        ? error.data.error.message
        : `Request failed with status ${response.status}`,
    );
  }
  const result = schema.safeParse(payload);
  if (!result.success)
    throw new Error("The API returned an unexpected response.");
  return result.data;
}

export const api = {
  config: async (): Promise<RuntimeConfig> =>
    parse(await fetch("/api/config"), configSchema),
  runs: async (): Promise<Run[]> =>
    parse(await fetch("/api/runs"), runListSchema),
  run: async (id: string): Promise<Run> =>
    parse(await fetch(`/api/runs/${id}`), runSchema),
  createImageRun: async (form: FormData): Promise<Run> =>
    parse(
      await fetch("/api/runs/from-image", {
        method: "POST",
        body: form,
      }),
      runSchema,
    ),
  createPromptRun: async (request: {
    name: string;
    initialPrompt: string;
    iterationPrompt: string;
    iterations: number;
    settings: ImageGenerationSettings;
    estimatedBudgetMicroUsd?: number;
    phases?: Array<{
      name: string;
      prompt: string;
      requestedSteps: number;
      promptImprovementId?: string;
    }>;
    initialPromptImprovementId?: string;
  }): Promise<Run> =>
    parse(
      await fetch("/api/runs/from-prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      }),
      runSchema,
    ),
  costEstimate: async (request: {
    model: string;
    size: string;
    quality: string;
    iterations: number;
    completedCostMicroUsd?: number;
    originType?: "uploadedImage" | "textPrompt" | "branch";
  }): Promise<CostEstimate> =>
    parse(
      await fetch("/api/cost-estimates", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      }),
      costEstimateSchema,
    ),
  startRun: async (id: string, key: string): Promise<Run> =>
    parse(
      await fetch(`/api/runs/${id}/start`, {
        method: "POST",
        headers: key ? { "X-OpenAI-API-Key": key } : undefined,
      }),
      runSchema,
    ),
  continueRun: async (
    id: string,
    additionalIterations: number,
    key: string,
    budget: number | null,
    removeBudget: boolean,
  ): Promise<Run> =>
    parse(
      await fetch(`/api/runs/${id}/continue`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(key ? { "X-OpenAI-API-Key": key } : {}),
        },
        body: JSON.stringify({
          additionalIterations,
          estimatedBudgetMicroUsd: budget,
          removeBudget,
        }),
      }),
      runSchema,
    ),
  appendPhase: async (
    runId: string,
    request: {
      name: string;
      prompt: string;
      requestedSteps: number;
      promptImprovementId?: string;
      startImmediately?: boolean;
      estimatedBudgetMicroUsd?: number;
      removeBudget?: boolean;
    },
    key: string,
  ): Promise<RunPhase> =>
    parse(
      await fetch(`/api/runs/${runId}/phases`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(key ? { "X-OpenAI-API-Key": key } : {}),
        },
        body: JSON.stringify(request),
      }),
      runPhaseSchema,
    ),
  candidateEstimate: async (request: {
    runId: string;
    candidateCount: number;
    newPhase?: { name: string; prompt: string; requestedSteps: number };
  }): Promise<CandidateEstimate> =>
    parse(
      await fetch("/api/candidate-estimates", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      }),
      candidateEstimateSchema,
    ),
  createCandidateBatch: async (
    runId: string,
    request: {
      candidateCount: number;
      newPhase?: {
        name: string;
        prompt: string;
        requestedSteps: number;
        promptImprovementId?: string;
      };
      estimatedBudgetMicroUsd?: number;
      removeBudget?: boolean;
      startImmediately?: boolean;
    },
    key: string,
  ): Promise<CandidateBatch> =>
    parse(
      await fetch(`/api/runs/${runId}/candidate-batches`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(key ? { "X-OpenAI-API-Key": key } : {}),
        },
        body: JSON.stringify(request),
      }),
      candidateBatchSchema,
    ),
  candidateBatches: async (runId: string): Promise<CandidateBatch[]> =>
    parse(
      await fetch(`/api/runs/${runId}/candidate-batches`),
      candidateBatchListSchema,
    ),
  candidateBatch: async (batchId: string): Promise<CandidateBatch> =>
    parse(
      await fetch(`/api/candidate-batches/${batchId}`),
      candidateBatchSchema,
    ),
  cancelCandidateBatch: async (batchId: string): Promise<CandidateBatch> =>
    parse(
      await fetch(`/api/candidate-batches/${batchId}/cancel`, {
        method: "POST",
      }),
      candidateBatchSchema,
    ),
  retryCandidateBatch: async (
    batchId: string,
    key: string,
  ): Promise<CandidateBatch> =>
    parse(
      await fetch(`/api/candidate-batches/${batchId}/retry`, {
        method: "POST",
        headers: key ? { "X-OpenAI-API-Key": key } : undefined,
      }),
      candidateBatchSchema,
    ),
  selectCandidate: async (
    batchId: string,
    candidateId: string,
    key: string,
  ): Promise<SelectCandidateResponse> =>
    parse(
      await fetch(`/api/candidate-batches/${batchId}/select`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(key ? { "X-OpenAI-API-Key": key } : {}),
        },
        body: JSON.stringify({ candidateId }),
      }),
      selectCandidateResponseSchema,
    ),
  branchCandidate: async (
    candidateId: string,
    request: {
      name: string;
      prompt: string;
      iterations: number;
    },
  ): Promise<Run> =>
    parse(
      await fetch(`/api/candidates/${candidateId}/branches`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      }),
      runSchema,
    ),
  improvePrompt: async (
    request: {
      purpose: PromptPurpose;
      style: PromptImprovementStyle;
      originalPrompt: string;
      runId?: string;
      phaseId?: string;
      contextArtifactId?: string;
      includeImageContext?: boolean;
    },
    key: string,
  ): Promise<PromptImprovement> =>
    parse(
      await fetch("/api/prompt-improvements", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(key ? { "X-OpenAI-API-Key": key } : {}),
        },
        body: JSON.stringify(request),
      }),
      promptImprovementSchema,
    ),
  acceptPrompt: async (
    id: string,
    acceptedPrompt: string,
    target: {
      targetType: "initialPrompt" | "plannedPhase" | "newPhaseDraft";
      targetRunId?: string;
      targetPhaseId?: string;
    } = { targetType: "newPhaseDraft" },
  ): Promise<PromptImprovement> =>
    parse(
      await fetch(`/api/prompt-improvements/${id}/accept`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...target, acceptedPrompt }),
      }),
      promptImprovementSchema,
    ),
  rejectPrompt: async (id: string): Promise<PromptImprovement> =>
    parse(
      await fetch(`/api/prompt-improvements/${id}/reject`, { method: "POST" }),
      promptImprovementSchema,
    ),
  promptImprovements: async (runId: string): Promise<PromptImprovement[]> => {
    const result = await parse(
      await fetch(`/api/runs/${runId}/prompt-improvements`),
      promptImprovementListSchema,
    );
    return result.items;
  },
  stopRun: async (id: string) =>
    parse(
      await fetch(`/api/runs/${id}/stop`, { method: "POST" }),
      stopRunSchema,
    ),
  retryStep: async (id: string, index: number, key: string) =>
    parse(
      await fetch(`/api/runs/${id}/steps/${index}/retry`, {
        method: "POST",
        headers: key ? { "X-OpenAI-API-Key": key } : undefined,
      }),
      retryStepSchema,
    ),
  telemetry: async (id: string): Promise<RunTelemetry> =>
    parse(await fetch(`/api/runs/${id}/telemetry`), runTelemetrySchema),
  deleteRun: async (id: string): Promise<DeleteRunResult> =>
    parse(
      await fetch(`/api/runs/${id}`, { method: "DELETE" }),
      deleteRunSchema,
    ),
  lineage: async (runId: string): Promise<Lineage> =>
    parse(await fetch(`/api/runs/${runId}/lineage`), lineageSchema),
  sequence: async (
    runId: string,
    scope: "run" | "lineagePath" = "lineagePath",
  ): Promise<SequenceProjection> =>
    parse(
      await fetch(`/api/runs/${runId}/sequence?scope=${scope}`),
      sequenceProjectionSchema,
    ),
  compare: async (
    artifactAId: string,
    artifactBId: string,
  ): Promise<Comparison> =>
    parse(
      await fetch("/api/comparisons", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ artifactAId, artifactBId }),
      }),
      comparisonSchema,
    ),
  branch: async (
    runId: string,
    request: {
      artifactId: string;
      name: string;
      prompt: string;
      model: string;
      size: string;
      quality: string;
      outputFormat: string;
      iterations: number;
    },
  ): Promise<Run> =>
    parse(
      await fetch(`/api/runs/${runId}/branches`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      }),
      runSchema,
    ),
  startDrift: async (runId: string): Promise<LocalJob> =>
    parse(
      await fetch(`/api/runs/${runId}/drift-analysis`, { method: "POST" }),
      localJobSchema,
    ),
  driftSeries: async (runId: string): Promise<DriftSeries> =>
    parse(await fetch(`/api/runs/${runId}/drift-series`), driftSeriesSchema),
  localJob: async (jobId: string): Promise<LocalJob> =>
    parse(await fetch(`/api/local-jobs/${jobId}`), localJobSchema),
  cancelLocalJob: async (jobId: string): Promise<LocalJob> =>
    parse(
      await fetch(`/api/local-jobs/${jobId}/cancel`, { method: "POST" }),
      localJobSchema,
    ),
  exportCapabilities: async (): Promise<ExportCapabilities> =>
    parse(await fetch("/api/export-capabilities"), exportCapabilitiesSchema),
  exports: async (runId?: string): Promise<MediaExport[]> =>
    parse(
      await fetch(runId ? `/api/runs/${runId}/exports` : "/api/exports"),
      mediaExportListSchema,
    ),
  export: async (exportId: string): Promise<MediaExport> =>
    parse(await fetch(`/api/exports/${exportId}`), mediaExportSchema),
  createExport: async (
    runId: string,
    settings: ExportSettings,
  ): Promise<MediaExport> =>
    parse(
      await fetch(`/api/runs/${runId}/exports`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(settings),
      }),
      mediaExportSchema,
    ),
  cancelExport: async (exportId: string): Promise<MediaExport> =>
    parse(
      await fetch(`/api/exports/${exportId}/cancel`, { method: "POST" }),
      mediaExportSchema,
    ),
  retryExport: async (exportId: string): Promise<MediaExport> =>
    parse(
      await fetch(`/api/exports/${exportId}/retry`, { method: "POST" }),
      mediaExportSchema,
    ),
  deleteExport: async (exportId: string) =>
    parse(
      await fetch(`/api/exports/${exportId}`, { method: "DELETE" }),
      exportDeleteSchema,
    ),
  exportPreview: async (request: {
    runId: string;
    sequenceScope: "run" | "lineagePath";
    frameOrdinal: number;
    resolutionMode: "sourceMaximum" | "preset" | "custom";
    width: number;
    height: number;
    fitMode: "contain" | "cover" | "stretch";
    backgroundColor: string;
    includeFrameLabels: boolean;
    includeBranchLabels: boolean;
    includePhaseLabels: boolean;
    includePromptCaptions: boolean;
    promptCaptionMaxCharacters: number;
  }): Promise<Blob> => {
    const response = await fetch("/api/exports/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    if (!response.ok) {
      const payload: unknown = await response.json();
      const error = errorSchema.safeParse(payload);
      throw new Error(
        error.success
          ? error.data.error.message
          : `Request failed with status ${response.status}`,
      );
    }
    return response.blob();
  },
};
