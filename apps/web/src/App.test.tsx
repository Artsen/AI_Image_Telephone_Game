import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const source = {
  id: "source-1",
  runId: "run-1",
  stepId: null,
  kind: "source",
  displayName: "fixture.png",
  mediaType: "image/png",
  sizeBytes: 80,
  width: 8,
  height: 6,
  createdAt: "2026-08-01T12:00:00Z",
  url: "/source",
  downloadUrl: "/source/download",
};
const artifact = (index: number) => ({
  id: `output-${index}`,
  runId: "run-1",
  stepId: `step-${index}`,
  kind: "generated",
  displayName: `fixture-step-${index}.png`,
  mediaType: "image/png",
  sizeBytes: 90 + index,
  width: 8,
  height: 6,
  createdAt: `2026-08-01T12:00:0${index}Z`,
  url: `/output-${index}`,
  downloadUrl: `/output-${index}/download`,
});
const step = (index: number) => ({
  id: `step-${index}`,
  runId: "run-1",
  index,
  status: "completed",
  inputArtifactId: index === 1 ? "source-1" : `output-${index - 1}`,
  outputArtifactId: `output-${index}`,
  model: "gpt-image-2",
  promptSnapshot: "Replicate",
  latencyMs: 100 * index,
  retryCount: 0,
  errorCode: null,
  errorMessage: null,
  createdAt: `2026-08-01T12:00:0${index - 1}Z`,
  startedAt: `2026-08-01T12:00:0${index - 1}Z`,
  completedAt: `2026-08-01T12:00:0${index}Z`,
});
const makeRun = (status = "completed", completed = 3, requested = 3) => ({
  id: "run-1",
  name: "Saved run",
  status,
  sourceFileName: "fixture.png",
  sourceArtifactId: "source-1",
  prompt: "Replicate",
  model: "gpt-image-2",
  requestedIterations: requested,
  completedIterations: completed,
  createdAt: "2026-08-01T12:00:00Z",
  startedAt: status === "draft" ? null : "2026-08-01T12:00:00Z",
  completedAt: status === "completed" ? "2026-08-01T12:00:03Z" : null,
  totalLatencyMs: completed ? completed * 100 : 0,
  sourceArtifact: source,
  steps: Array.from({ length: completed }, (_, index) => step(index + 1)),
  artifacts: [
    source,
    ...Array.from({ length: completed }, (_, index) => artifact(index + 1)),
  ],
});
const config = {
  apiVersion: "v1",
  defaultModel: "gpt-image-2",
  models: [
    {
      id: "gpt-image-2",
      label: "GPT Image 2",
      deprecated: false,
      supportsEditing: true,
      supportsMask: true,
      supportsPartialImages: false,
      supportedSizes: ["auto"],
      supportedQualities: ["medium"],
      supportedFormats: ["png"],
    },
  ],
  apiKeyConfigured: false,
  mockGeneration: false,
  maxUploadBytes: 20 * 1024 * 1024,
  supportedMediaTypes: ["image/png"],
};

beforeEach(() => {
  sessionStorage.clear();
  localStorage.clear();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/config")) return Response.json(config);
      if (url.endsWith("/api/runs") && !init?.method) return Response.json([]);
      if (url.endsWith("/api/runs") && init?.method === "POST")
        return Response.json(makeRun("draft", 0, 5), { status: 201 });
      if (url.endsWith("/start"))
        return Response.json(makeRun("queued", 0, 5), { status: 202 });
      return Response.json(makeRun("completed", 5, 5));
    }),
  );
});

describe("Image Telephone workspace", () => {
  it("updates the estimated cost for advanced size, quality, and iteration settings", async () => {
    const estimateRequests: Array<Record<string, unknown>> = [];
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/config"))
          return Response.json({
            ...config,
            models: [
              {
                ...config.models[0],
                supportedSizes: ["auto", "1024x1024"],
                supportedQualities: ["medium", "high"],
              },
            ],
          });
        if (url.endsWith("/api/cost-estimates")) {
          estimateRequests.push(JSON.parse(String(init?.body)));
          return Response.json(costEstimate(159_000));
        }
        return Response.json([]);
      },
    );
    render(<App />);
    await userEvent.click(await screen.findByText("Advanced settings"));
    await userEvent.selectOptions(
      screen.getByLabelText("Output size"),
      "1024x1024",
    );
    await userEvent.selectOptions(screen.getByLabelText("Quality"), "high");
    fireEvent.change(screen.getByLabelText("Iterations"), {
      target: { value: "3" },
    });
    expect(await screen.findByText("$0.159")).toBeVisible();
    expect(estimateRequests.at(-1)).toMatchObject({
      iterations: 3,
      size: "1024x1024",
      quality: "high",
    });
  });

  it("selects an iteration count between one and fifty", async () => {
    render(<App />);
    const input = await screen.findByLabelText("Iterations");
    expect(input).toHaveValue(5);
    await userEvent.click(screen.getByLabelText("Increase iterations"));
    expect(input).toHaveValue(6);
    await userEvent.clear(input);
    await userEvent.type(input, "99");
    expect(input).toHaveValue(50);
  });

  it("requires a file and temporary key before starting", async () => {
    render(<App />);
    const start = await screen.findByRole("button", {
      name: "Start 5-step run",
    });
    expect(start).toBeDisabled();
    await uploadSource();
    expect(start).toBeDisabled();
    await userEvent.type(
      screen.getByLabelText("Temporary OpenAI API key"),
      "sk-test",
    );
    expect(start).toBeEnabled();
  });

  it("identifies mock mode and does not request an API key", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL) =>
        String(input).endsWith("/api/config")
          ? Response.json({ ...config, mockGeneration: true })
          : Response.json([]),
    );
    render(<App />);
    expect(
      await screen.findByText("Mock mode is active.", { exact: false }),
    ).toBeVisible();
    expect(
      screen.queryByLabelText("Temporary OpenAI API key"),
    ).not.toBeInTheDocument();
  });

  it("shows the mock estimate and optional budget input", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/config"))
          return Response.json({ ...config, mockGeneration: true });
        if (url.endsWith("/api/cost-estimates"))
          return Response.json(costEstimate(0, "mock"));
        return Response.json([]);
      },
    );
    render(<App />);
    await userEvent.click(await screen.findByText("Advanced settings"));
    expect(screen.getByLabelText("Estimated spending limit")).toBeVisible();
    expect(await screen.findByText("Mock estimate")).toBeVisible();
    expect(await screen.findByText("$0.00")).toBeVisible();
  });

  it("starts with the original and appends completed frames in order", async () => {
    render(<App />);
    await uploadSource();
    await userEvent.type(
      screen.getByLabelText("Temporary OpenAI API key"),
      "sk-test",
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Start 5-step run" }),
    );
    expect(
      await screen.findByRole("button", { name: /^Source/ }),
    ).toBeInTheDocument();
    await waitFor(() =>
      expect(
        screen.getByRole("region", { name: "Run progress" }),
      ).toHaveTextContent("5 of 5 complete"),
    );
    expect(screen.getAllByRole("button", { name: /^Step [1-5]/ })).toHaveLength(
      5,
    );
  });

  it("updates the selected preview from a grid frame", async () => {
    restoreRun(makeRun());
    render(<App />);
    await userEvent.click(
      await screen.findByRole("button", { name: /^Step 1/ }),
    );
    expect(
      screen.getByRole("img", { name: "fixture-step-1.png" }),
    ).toBeInTheDocument();
    expect(screen.getByText("100 ms")).toBeInTheDocument();
  });

  it("shows attempt history, missing usage, request ID copy, and exports", async () => {
    const completed = makeRun("completed", 1, 1);
    completed.steps[0] = {
      ...completed.steps[0],
      providerRequestId: "req_123",
      attempts: [
        {
          id: "attempt-1",
          stepId: "step-1",
          attemptNumber: 1,
          status: "succeeded",
          startedAt: "2026-08-01T12:00:00Z",
          completedAt: "2026-08-01T12:00:01Z",
          latencyMs: 1000,
          providerRequestId: "req_123",
          providerStatusCode: 200,
          errorCode: null,
          errorMessage: null,
          retryDelayMs: null,
          retryReason: null,
        },
      ],
    } as (typeof completed.steps)[number];
    restoreRun(completed);
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });
    render(<App />);
    expect(
      await screen.findByText("Usage not returned by provider"),
    ).toBeVisible();
    await userEvent.click(screen.getByText("Attempt history (1)"));
    expect(screen.getByText("Attempt 1")).toBeVisible();
    await userEvent.click(
      screen.getByRole("button", { name: "Copy provider request ID" }),
    );
    expect(writeText).toHaveBeenCalledWith("req_123");
    expect(screen.getByRole("link", { name: "Export JSON" })).toHaveAttribute(
      "href",
      "/api/runs/run-1/telemetry.json",
    );
    expect(screen.getByRole("link", { name: "Export CSV" })).toBeVisible();
  });

  it("requests a cooperative stop and renders the persisted stopped state", async () => {
    const running = makeRun("running", 0, 3);
    const canceled = {
      ...running,
      status: "canceled",
      stopRequestedAt: "2026-08-01T12:00:01Z",
      stopReason: "userRequested",
      stoppedAt: "2026-08-01T12:00:02Z",
    };
    let stopped = false;
    sessionStorage.setItem("image-telephone-run", running.id);
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/config"))
          return Response.json({ ...config, mockGeneration: true });
        if (url.endsWith("/stop") && init?.method === "POST") {
          stopped = true;
          return Response.json({
            runId: running.id,
            status: "running",
            stopRequestedAt: "2026-08-01T12:00:01Z",
            stopReason: "userRequested",
            message:
              "Stopping after the current image finishes. No additional steps will start.",
          });
        }
        if (url.endsWith(`/api/runs/${running.id}`))
          return Response.json(stopped ? canceled : running);
        if (url.endsWith("/api/runs")) return Response.json([running]);
        return Response.json({});
      },
    );
    render(<App />);
    await userEvent.click(
      await screen.findByRole("button", { name: "Stop after current step" }),
    );
    expect(
      await screen.findByText(
        "Run stopped after preserving the latest completed image.",
      ),
    ).toBeVisible();
  });

  it("adds steps to the existing run", async () => {
    const completed = makeRun();
    const continued = makeRun("completed", 5, 5);
    let phaseRequest: Record<string, unknown> | null = null;
    restoreRun(completed);
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/config"))
          return Response.json({ ...config, apiKeyConfigured: true });
        if (url.endsWith("/api/runs") && !init?.method)
          return Response.json([completed]);
        if (url.endsWith("/phases")) {
          phaseRequest = JSON.parse(String(init?.body));
          return Response.json(
            {
              id: "phase-2",
              runId: "run-1",
              ordinal: 2,
              name: "Next phase",
              prompt: "Preserve the image",
              requestedSteps: 2,
              startStepIndex: 4,
              endStepIndex: 5,
              completedSteps: 0,
              status: "active",
              revision: 1,
              createdAt: "2026-08-03T10:00:00Z",
              startedAt: "2026-08-03T10:00:00Z",
              completedAt: null,
            },
            { status: 201 },
          );
        }
        return Response.json(continued);
      },
    );
    render(<App />);
    await screen.findByText("Continue experiment");
    expect(screen.queryByLabelText("Additional steps")).not.toBeInTheDocument();
    const trigger = screen.getByRole("button", {
      name: "Add first evolution phase",
    });
    await userEvent.click(trigger);
    const dialog = screen.getByRole("dialog", {
      name: "Add an evolution phase",
    });
    fireEvent.change(within(dialog).getByLabelText("Phase name"), {
      target: { value: "Color study" },
    });
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Close phase dialog" }),
    );
    expect(trigger).toHaveFocus();
    await userEvent.click(trigger);
    expect(
      within(screen.getByRole("dialog")).getByLabelText("Phase name"),
    ).toHaveValue("Color study");
    fireEvent.change(
      within(screen.getByRole("dialog")).getByLabelText("Relative edit prompt"),
      {
        target: {
          value: "Preserve the image and shift the palette toward green.",
        },
      },
    );
    const additional = within(screen.getByRole("dialog")).getByLabelText(
      "Additional steps",
    );
    fireEvent.change(additional, { target: { value: "2" } });
    await userEvent.selectOptions(
      within(screen.getByRole("dialog")).getByLabelText(
        "Continuation budget action",
      ),
      "update",
    );
    await userEvent.type(
      within(screen.getByRole("dialog")).getByLabelText(
        "New estimated spending limit",
      ),
      "1.50",
    );
    await userEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Add phase and start",
      }),
    );
    await waitFor(() =>
      expect(
        screen.getByRole("region", { name: "Run progress" }),
      ).toHaveTextContent("5 of 5 complete"),
    );
    expect(screen.getAllByRole("button", { name: /^Step [1-5]/ })).toHaveLength(
      5,
    );
    expect(phaseRequest).toMatchObject({
      name: "Color study",
      requestedSteps: 2,
      estimatedBudgetMicroUsd: 1_500_000,
      startImmediately: true,
    });
  });

  it("confirms deletion and removes the run from history", async () => {
    const completed = makeRun();
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/config")) return Response.json(config);
        if (init?.method === "DELETE")
          return Response.json({
            runId: "run-1",
            deleted: true,
            deletedFiles: 4,
            cleanupPending: false,
          });
        return Response.json([completed]);
      },
    );
    render(<App />);
    await userEvent.click(
      primaryNavigation().getByRole("button", { name: "History" }),
    );
    await userEvent.click(await screen.findByLabelText("Delete Saved run"));
    expect(screen.getByRole("alertdialog")).toHaveTextContent("3 step records");
    await userEvent.click(screen.getByRole("button", { name: "Delete run" }));
    await waitFor(() =>
      expect(screen.queryByText("Saved run")).not.toBeInTheDocument(),
    );
  });

  it("restores the completed results state after refresh", async () => {
    const completed = makeRun();
    restoreRun(completed);
    render(<App />);
    expect(await screen.findByText("Telephone sequence")).toBeInTheDocument();
    expect(screen.getByText("Continue experiment")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Run history" }),
    ).toBeInTheDocument();
  });

  it("disables continuation when the run reaches its step capacity", async () => {
    const completed = makeRun("completed", 3, 50);
    restoreRun(completed);
    render(<App />);
    const action = await screen.findByRole("button", {
      name: "Add first evolution phase",
    });
    expect(action).toBeDisabled();
    expect(
      screen.getByText("This run has reached the 50-step limit."),
    ).toBeVisible();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("compares lineage frames, switches modes, and opens branch settings", async () => {
    const completed = { ...makeRun("completed", 2, 2), lineageId: "lineage-1" };
    const frames = [source, artifact(1), artifact(2)].map((item, index) => ({
      artifactId: item.id,
      runId: completed.id,
      runName: completed.name,
      lineageId: "lineage-1",
      stepIndex: index === 0 ? null : index,
      label: index === 0 ? "Source" : `Step ${index}`,
      kind: item.kind,
      url: item.url,
      width: item.width,
      height: item.height,
      createdAt: item.createdAt,
    }));
    restoreRun(completed);
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/config")) return Response.json(config);
        if (url.endsWith("/api/runs")) return Response.json([completed]);
        if (url.includes("/sequence"))
          return Response.json({
            scope: "lineagePath",
            frames,
            boundaries: [],
            complete: true,
            warnings: [],
          });
        if (url.endsWith("/lineage"))
          return Response.json({
            id: "lineage-1",
            runs: [
              {
                id: completed.id,
                name: completed.name,
                status: completed.status,
                lineageId: "lineage-1",
                parentRunId: null,
                branchSourceStepIndex: null,
                branchSourceFrameLabel: null,
                branchSourceRunNameSnapshot: null,
                createdAt: completed.createdAt,
                completedIterations: 2,
                requestedIterations: 2,
              },
            ],
          });
        if (url.endsWith("/drift-series"))
          return Response.json({
            runId: completed.id,
            sequence: {
              scope: "lineagePath",
              frames,
              boundaries: [],
              complete: true,
              warnings: [],
            },
            points: frames.map((frame) => ({
              frame,
              previous: null,
              source: null,
            })),
            job: null,
          });
        if (url.endsWith("/api/comparisons"))
          return Response.json({
            id: "comparison-1",
            artifactAId: source.id,
            artifactBId: artifact(2).id,
            metrics: {
              ssim: 0.75,
              pHashDistance: 12,
              pHashNormalized: 0.1875,
              colorDistance: 0.2,
              edgeSimilarity: 0.8,
              meanAbsoluteDifference: 0.12,
              driftIndex: 21.4,
            },
            metricVersion: "drift-v1",
            normalizationVersion: "contain-512-srgb-gray-v1",
            normalizedWidth: 512,
            normalizedHeight: 512,
            createdAt: "2026-08-01T12:01:00Z",
            cached: false,
          });
        return Response.json(completed);
      },
    );
    render(<App />);
    await userEvent.click(
      primaryNavigation().getByRole("button", { name: "Compare" }),
    );
    expect(await screen.findByText("Compare frames")).toBeVisible();
    expect(await screen.findByText("21.4")).toBeVisible();
    await userEvent.click(screen.getByRole("tab", { name: "overlay" }));
    expect(screen.getByLabelText("B opacity 50%")).toBeVisible();
    await userEvent.click(
      screen.getByRole("button", { name: "Branch from B" }),
    );
    expect(screen.getByRole("dialog")).toHaveTextContent("Branch from Step 2");
    expect(screen.getByLabelText("Added instructions")).toHaveValue(
      "Replicate",
    );
  });

  it("renders normalized API errors", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/config")) return Response.json(config);
        if (url.endsWith("/api/runs") && !init?.method)
          return Response.json([]);
        return Response.json(
          {
            error: {
              code: "rate_limit",
              message: "Try again later.",
              requestId: "req",
            },
          },
          { status: 429 },
        );
      },
    );
    render(<App />);
    await uploadSource();
    await userEvent.type(
      screen.getByLabelText("Temporary OpenAI API key"),
      "sk-test",
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Start 5-step run" }),
    );
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Try again later.",
    );
  });
});

function costEstimate(total: number, basis = "catalogEstimate") {
  const usd = (total / 1_000_000).toFixed(6);
  return {
    pricingVersion: "openai-gpt-image-2-2026-08-02",
    currency: "USD",
    iterations: 3,
    perStepEstimateMicroUsd: total / 3,
    perStepEstimateUsd: (total / 3 / 1_000_000).toFixed(6),
    totalEstimateMicroUsd: total,
    totalEstimateUsd: usd,
    minimumEstimateMicroUsd: total,
    minimumEstimateUsd: usd,
    maximumEstimateMicroUsd: total,
    maximumEstimateUsd: usd,
    newEstimatedTotalMicroUsd: total,
    newEstimatedTotalUsd: usd,
    estimateBasis: basis,
    includesInputTokenEstimate: false,
    assumptions: [],
    warning:
      basis === "mock"
        ? "Mock estimate. No provider request will occur."
        : "Input usage excluded.",
    catalog: {
      provider: "openai",
      model: "gpt-image-2",
      version: "openai-gpt-image-2-2026-08-02",
      currency: "USD",
      effectiveDate: "2026-08-02",
      verifiedAt: "2026-08-02",
      sourceNote: "Official OpenAI documentation",
    },
  };
}

async function uploadSource() {
  await userEvent.upload(
    await screen.findByLabelText("Source image upload"),
    new File(["image"], "image.png", { type: "image/png" }),
  );
}

function restoreRun(run: ReturnType<typeof makeRun>) {
  sessionStorage.setItem("image-telephone-run", run.id);
  (fetch as ReturnType<typeof vi.fn>).mockImplementation(
    async (input: RequestInfo | URL) =>
      String(input).endsWith("/api/config")
        ? Response.json(config)
        : Response.json([run]),
  );
}

function primaryNavigation() {
  return within(screen.getByRole("navigation", { name: "Primary" }));
}
