import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { Run } from "@image-telephone/contracts";
import { describe, expect, it, vi } from "vitest";
import { CandidateDecisionPanel } from "./CandidateDecisionPanel";

const createdAt = "2026-08-03T12:00:00Z";
const artifact = (ordinal: number) => ({
  id: `artifact-${ordinal}`,
  runId: "run-1",
  stepId: "step-2",
  kind: "candidate",
  displayName: `candidate-${ordinal}.png`,
  mediaType: "image/png",
  sizeBytes: 100,
  width: 64,
  height: 64,
  createdAt,
  url: `/api/artifacts/artifact-${ordinal}/content`,
  downloadUrl: `/api/artifacts/artifact-${ordinal}/download`,
});
const candidate = (ordinal: number) => ({
  id: `candidate-${ordinal}`,
  batchId: "batch-1",
  ordinal,
  status: "completed" as const,
  artifactId: `artifact-${ordinal}`,
  artifact: artifact(ordinal),
  latencyMs: 100,
  retryCount: 0,
  providerRequestId: `request-${ordinal}`,
  resolvedModel: "gpt-image-2",
  usage: {
    inputTextTokens: null,
    cachedInputTextTokens: null,
    inputImageTokens: null,
    cachedInputImageTokens: null,
    outputImageTokens: null,
    totalTokens: null,
  },
  estimatedCostMicroUsd: 0,
  estimatedCostUsd: "0.000000",
  costBasis: "mock" as const,
  pricingVersion: "test",
  costComplete: true,
  errorCode: null,
  errorMessage: null,
  attempts: [],
  branchCount: 0,
  createdAt,
  startedAt: createdAt,
  completedAt: createdAt,
  selectedAt: null,
});

const run = {
  id: "run-1",
  name: "Decision run",
  status: "awaitingSelection",
  iterationPrompt: "Preserve the composition",
  candidateBatches: [
    {
      id: "batch-1",
      runId: "run-1",
      phaseId: "phase-2",
      targetStepId: "step-2",
      targetStepIndex: 2,
      phaseStepIndex: 1,
      sourceArtifactId: "source-1",
      sourceRunNameSnapshot: "Decision run",
      sourceFrameLabel: "Step 1",
      sourceWidth: 64,
      sourceHeight: 64,
      sourceMediaType: "image/png",
      lineageIdSnapshot: "lineage-1",
      phaseNameSnapshot: "Decision phase",
      phaseOrdinalSnapshot: 2,
      operation: "edit",
      promptSnapshot: "Shift the color",
      settings: {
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
      },
      settingsSchemaVersion: "v1",
      model: "gpt-image-2",
      candidateCount: 2,
      status: "awaitingSelection",
      selectedCandidateId: null,
      completedCandidates: 2,
      failedCandidates: 0,
      estimatedCostMicroUsd: 0,
      estimatedCostUsd: "0.000000",
      observedCostMicroUsd: 0,
      observedCostUsd: "0.000000",
      pricingVersion: "test",
      previousRunStatus: "completed",
      cancelRequestedAt: null,
      candidates: [candidate(1), candidate(2)],
      createdAt,
      startedAt: createdAt,
      readyAt: createdAt,
      resolvedAt: null,
      completedAt: createdAt,
      errorCode: null,
      errorMessage: null,
    },
  ],
} as unknown as Run;

describe("CandidateDecisionPanel", () => {
  it("supports comparison, confirmation, and controlled promotion", async () => {
    render(
      <CandidateDecisionPanel
        run={run}
        temporaryKey=""
        onRunUpdate={vi.fn()}
      />,
    );

    expect(screen.getByText("Choose the next frame")).toBeInTheDocument();
    expect(screen.getAllByRole("img")).toHaveLength(2);
    const compare = screen.getAllByLabelText("Compare");
    await userEvent.click(compare[0]);
    await userEvent.click(compare[1]);
    expect(
      screen.getByRole("button", { name: "Difference" }),
    ).toBeInTheDocument();

    await userEvent.click(
      screen.getAllByRole("button", { name: "Use this frame" })[0],
    );
    expect(screen.getByText("Commit this candidate?")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Commit and continue" }),
    ).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));

    await userEvent.click(
      screen.getAllByRole("button", { name: "Promote" })[0],
    );
    expect(
      screen.getByText("Promote candidate to a branch"),
    ).toBeInTheDocument();
    expect(screen.getByLabelText("Branch name")).toHaveValue(
      "Decision run / Candidate A",
    );
    expect(
      screen.getAllByRole("button", { name: "Promote" })[1],
    ).toBeDisabled();
  });
});
