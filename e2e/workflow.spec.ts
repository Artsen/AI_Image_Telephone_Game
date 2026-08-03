import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import path from "node:path";

test("run three steps, append two, refresh, and delete", async ({
  page,
}, testInfo) => {
  const runName = `E2E telephone run ${testInfo.project.name}-${Date.now()}-${testInfo.workerIndex}`;
  const errors: string[] = [];
  let deleting = false;
  page.on("console", (message) => {
    if (message.type() === "error" && !deleting) errors.push(message.text());
  });
  await page.goto("/");
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(process.cwd(), "e2e", "fixtures", "source.png"));
  await page.getByLabel("Run name").fill(runName);
  await page.getByRole("spinbutton", { name: "Iterations" }).fill("3");
  await page.getByText("Advanced settings").click();
  await page.getByLabel("Output size").selectOption("1024x1024");
  await page.getByLabel("Quality").selectOption("low");
  await page.getByLabel("Estimated spending limit").fill("1.00");
  await expect(page.getByText("Mock estimate", { exact: true })).toBeVisible();
  await expect(page.getByText("$0.00").first()).toBeVisible();
  await page.getByRole("button", { name: "Start 3-step run" }).click();

  await expect(page.getByRole("button", { name: /^Source/ })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 1 / })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 2 / })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 3 / })).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("3 of 3 complete");

  await expect(page.getByLabel("Additional steps")).toHaveCount(0);
  const continueButton = page.getByRole("button", {
    name: "Add another phase",
  });
  await expect(continueButton).toBeVisible();
  await testInfo.attach("continuation-compact", {
    body: await page.screenshot({ fullPage: true }),
    contentType: "image/png",
  });
  await continueButton.click();
  let phaseDialog = page.getByRole("dialog", {
    name: "Add an evolution phase",
  });
  await expect(phaseDialog).toBeVisible();
  await expect(
    phaseDialog.getByAltText("Frame used to start the new phase"),
  ).toBeVisible();
  await phaseDialog.getByLabel("Phase name").fill("Palette evolution");
  await page.keyboard.press("Escape");
  await expect(phaseDialog).toBeHidden();
  await expect(continueButton).toBeFocused();
  await continueButton.click();
  phaseDialog = page.getByRole("dialog", { name: "Add an evolution phase" });
  await expect(phaseDialog.getByLabel("Phase name")).toHaveValue(
    "Palette evolution",
  );
  await phaseDialog.getByText("Refine prompt with AI").click();
  await phaseDialog
    .getByLabel("Continuation budget action")
    .selectOption("update");
  await phaseDialog.getByLabel("New estimated spending limit").fill("1.25");
  await phaseDialog.getByLabel("Additional steps").fill("2");
  const dialogA11y = await new AxeBuilder({ page })
    .include(".add-phase-dialog")
    .analyze();
  expect(
    dialogA11y.violations.filter((item) =>
      ["serious", "critical"].includes(item.impact ?? ""),
    ),
  ).toEqual([]);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await testInfo.attach("continuation-dialog-expanded", {
    body: await page.screenshot({ fullPage: true }),
    contentType: "image/png",
  });
  await phaseDialog
    .getByRole("button", { name: "Add phase and start" })
    .click();
  await expect(page.getByRole("button", { name: /^Step 4 / })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 5 / })).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("5 of 5 complete");
  await expect(page.getByText("Estimated run cost")).toBeVisible();
  await testInfo.attach("completed-workspace", {
    body: await page.screenshot({ fullPage: true }),
    contentType: "image/png",
  });
  const jsonDownload = page.waitForEvent("download");
  await page.getByRole("link", { name: "Export JSON" }).click();
  expect((await jsonDownload).suggestedFilename()).toContain("telemetry.json");
  const csvDownload = page.waitForEvent("download");
  await page.getByRole("link", { name: "Export CSV" }).click();
  expect((await csvDownload).suggestedFilename()).toContain("telemetry.csv");

  await page.reload();
  await expect(page.getByRole("heading", { name: runName })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 5 / })).toBeVisible();
  await page.getByRole("button", { name: "Delete run" }).click();
  const dialog = page.getByRole("alertdialog");
  await expect(dialog).toContainText("5 step records");
  deleting = true;
  await dialog.getByRole("button", { name: "Delete run" }).click();
  await expect(
    page.getByRole("heading", { name: "Run history" }),
  ).toBeVisible();
  await expect(page.getByText(runName)).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("generate candidates, compare choices, select, and continue", async ({
  page,
}, testInfo) => {
  const runName = `Candidate workflow ${testInfo.project.name}-${Date.now()}`;
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  await page.goto("/");
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(process.cwd(), "e2e", "fixtures", "source.png"));
  await page.getByLabel("Run name").fill(runName);
  await page.getByRole("spinbutton", { name: "Iterations" }).fill("1");
  await page.getByRole("button", { name: "Start 1-step run" }).click();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("1 of 1 complete");

  await page.getByRole("button", { name: "Add another phase" }).click();
  const dialog = page.getByRole("dialog", { name: "Add an evolution phase" });
  await dialog.getByLabel("Phase name").fill("Candidate decision");
  await dialog
    .getByLabel("Relative edit prompt")
    .fill("Create a visible palette variation while preserving the layout");
  await dialog.getByLabel("Additional steps").fill("2");
  await dialog.getByText("Candidate set", { exact: true }).click();
  await dialog.getByLabel("Candidate count").selectOption("4");
  await expect(
    dialog.getByRole("button", { name: "Generate 4 candidates" }),
  ).toBeVisible();
  await dialog.getByRole("button", { name: "Generate 4 candidates" }).click();

  await expect(page.getByText("Choose the next frame")).toBeVisible();
  await expect(page.getByAltText("Candidate D")).toBeVisible();
  await expect(
    page.getByText("awaitingSelection", { exact: true }).first(),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  const decisionA11y = await new AxeBuilder({ page })
    .include(".candidate-decision")
    .analyze();
  expect(
    decisionA11y.violations.filter((item) =>
      ["serious", "critical"].includes(item.impact ?? ""),
    ),
  ).toEqual([]);
  await testInfo.attach("candidate-decision-grid", {
    body: await page.screenshot({ fullPage: true }),
    contentType: "image/png",
  });

  const compare = page.getByLabel("Compare");
  await compare.nth(0).check();
  await compare.nth(1).check();
  await page.getByRole("button", { name: "Difference" }).click();
  await expect(
    page.locator(".candidate-compare-stage.difference"),
  ).toBeVisible();
  await testInfo.attach("candidate-difference", {
    body: await page.screenshot({ fullPage: true }),
    contentType: "image/png",
  });

  await page.getByRole("button", { name: "Use this frame" }).nth(1).click();
  const confirm = page.getByRole("alertdialog", {
    name: "Commit this candidate?",
  });
  await expect(confirm).toContainText(
    "Other candidates remain in the decision history",
  );
  await confirm.getByRole("button", { name: "Commit and continue" }).click();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("3 of 3 complete");
  await expect(page.getByRole("button", { name: /^Step 2 / })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 3 / })).toBeVisible();
  await testInfo.attach("candidate-selected-sequence", {
    body: await page.screenshot({ fullPage: true }),
    contentType: "image/png",
  });
  expect(errors).toEqual([]);
});

test("stop after current step, preserve output, and continue", async ({
  page,
}, testInfo) => {
  const runName = `Stop workflow ${testInfo.project.name}-${Date.now()}`;
  await page.goto("/");
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(process.cwd(), "e2e", "fixtures", "source.png"));
  await page.getByLabel("Run name").fill(runName);
  await page.getByRole("spinbutton", { name: "Iterations" }).fill("3");
  await page.getByRole("button", { name: "Start 3-step run" }).click();
  const stop = page.getByRole("button", { name: "Stop after current step" });
  await expect(stop).toBeVisible();
  await stop.click();
  await expect(
    page.getByText("Stopping after the current image finishes."),
  ).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("1 of 3 complete");
  await expect(page.getByRole("button", { name: /^Step 1 / })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Step 2 / })).toHaveCount(0);
  await testInfo.attach("stopped-workspace", {
    body: await page.screenshot({ fullPage: true }),
    contentType: "image/png",
  });
  await page.getByRole("button", { name: "Add another phase" }).click();
  await page.getByRole("dialog").getByLabel("Additional steps").fill("1");
  await page
    .getByRole("dialog")
    .getByRole("button", { name: "Add phase and start" })
    .click();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("4 of 4 complete");
});

test("compare, analyze drift, and generate an independent branch", async ({
  page,
}, testInfo) => {
  const runName = `Branch workflow ${testInfo.project.name}-${Date.now()}`;
  await page.goto("/");
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(process.cwd(), "e2e", "fixtures", "source.png"));
  await page.getByLabel("Run name").fill(runName);
  await page.getByRole("spinbutton", { name: "Iterations" }).fill("2");
  await page.getByRole("button", { name: "Start 2-step run" }).click();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("2 of 2 complete");
  await page.getByRole("button", { name: "Compare and branch" }).click();
  await expect(
    page.getByRole("heading", { name: "Compare frames" }),
  ).toBeVisible();
  await expect(page.getByText("Drift Index", { exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "wipe" }).click();
  await expect(page.getByLabel(/Wipe 50%/)).toBeVisible();
  await page.getByRole("button", { name: "Analyze sequence" }).click();
  await expect(
    page.getByRole("columnheader", { name: "Source drift" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Branch from B" }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("Branch from Step 2");
  await dialog.getByLabel("Run name").fill(`${runName} child`);
  await dialog
    .getByLabel("Added instructions")
    .fill("Preserve the layout and use cooler colors.");
  await dialog.getByLabel("Iterations").fill("1");
  await dialog.getByRole("button", { name: "Create branch" }).click();
  await expect(
    page.getByRole("heading", { name: `${runName} child` }),
  ).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("1 of 1 complete");
  await page.getByRole("button", { name: "Compare and branch" }).click();
  await expect(page.getByText(`from ${runName} / Step 2`)).toBeVisible();
  await testInfo.attach("branch-comparison", {
    body: await page.screenshot({ fullPage: true }),
    contentType: "image/png",
  });
});

test("retry a failed logical iteration with mocked API contracts", async ({
  page,
}) => {
  let current = failedBrowserRun();
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    const method = route.request().method();
    if (url.pathname === "/api/config")
      return route.fulfill({ json: browserConfig });
    if (url.pathname === "/api/cost-estimates")
      return route.fulfill({ json: browserEstimate });
    if (url.pathname === "/api/runs" && method === "GET")
      return route.fulfill({ json: [] });
    if (url.pathname === "/api/runs/from-image" && method === "POST")
      return route.fulfill({
        status: 201,
        json: { ...current, status: "draft", steps: [] },
      });
    if (url.pathname.endsWith("/start"))
      return route.fulfill({ status: 202, json: current });
    if (url.pathname.endsWith("/steps/1/retry")) {
      current = completedBrowserRun();
      return route.fulfill({
        status: 202,
        json: {
          runId: current.id,
          stepIndex: 1,
          status: "queued",
          attemptNumber: 2,
        },
      });
    }
    if (url.pathname === `/api/runs/${current.id}`)
      return route.fulfill({ json: current });
    return route.fulfill({
      status: 404,
      json: {
        error: { code: "not_found", message: "Not found", requestId: "e2e" },
      },
    });
  });
  await page.goto("/");
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(process.cwd(), "e2e", "fixtures", "source.png"));
  await page.getByRole("spinbutton", { name: "Iterations" }).fill("2");
  await page.getByRole("button", { name: "Start 2-step run" }).click();
  await expect(page.getByText("Attempt history (1)")).toBeVisible();
  await page.getByText("Attempt history (1)").click();
  await expect(page.getByText("Attempt 1", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Retry iteration 1" }).click();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("2 of 2 complete");
  await page.getByRole("button", { name: /^Step 1 / }).click();
  await page.getByText("Attempt history (2)").click();
  await expect(page.getByText("Attempt 2", { exact: true })).toBeVisible();
});

test("generate a prompt root and continue with an edit", async ({
  page,
}, testInfo) => {
  const runName = `Prompt workflow ${testInfo.project.name}-${Date.now()}`;
  await page.goto("/");
  await page.getByRole("radio", { name: /Start from a prompt/ }).click();
  await page.getByLabel("Run name").fill(runName);
  await page
    .getByLabel("Describe the first image")
    .fill("A red chair centered in a bright white photography studio");
  await page
    .getByLabel("Relative edit prompt")
    .fill("Recreate the previous image faithfully without adding objects");
  await page.getByRole("spinbutton", { name: "Iterations" }).fill("1");
  await page.getByRole("button", { name: "Start 2-step run" }).click();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("2 of 2 complete");
  await expect(
    page.getByRole("button", { name: /First generated frame/ }),
  ).toBeVisible();
  await page.getByRole("button", { name: /First generated frame/ }).click();
  await expect(page.getByText("generate", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Add another phase" }).click();
  await page.getByRole("dialog").getByLabel("Additional steps").fill("1");
  await page
    .getByRole("dialog")
    .getByRole("button", { name: "Add phase and start" })
    .click();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("3 of 3 complete");
  await page.getByRole("button", { name: /^Step 3 / }).click();
  await expect(page.getByText("edit", { exact: true })).toBeVisible();
});

test("configure, preview, persist, and download a GIF export", async ({
  page,
}, testInfo) => {
  test.setTimeout(90_000);
  const runName = `Export workflow ${testInfo.project.name}-${Date.now()}`;
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  await page.goto("/");
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(process.cwd(), "e2e", "fixtures", "source.png"));
  await page.getByLabel("Run name").fill(runName);
  await page.getByRole("spinbutton", { name: "Iterations" }).fill("2");
  await page.getByRole("button", { name: "Start 2-step run" }).click();
  await expect(
    page.getByRole("region", { name: "Run progress" }),
  ).toContainText("2 of 2 complete");
  await page.getByRole("button", { name: "Export", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Exports" })).toBeVisible();
  await page.getByRole("radio", { name: /Animated GIF/ }).click();
  await page.getByLabel("Frame duration (ms)").fill("150");
  await page.getByLabel("First-frame hold (ms)").fill("300");
  await page.getByLabel("Last-frame hold (ms)").fill("450");
  await page.getByLabel("Prompt captions").check();
  await page.getByRole("button", { name: "Preview frame" }).click();
  await expect(page.getByAltText("Rendered preview of Source")).toBeVisible();
  await page.getByRole("button", { name: "Start export" }).click();
  const history = page.locator(".export-history-row").first();
  await expect(history).toContainText("completed", { timeout: 30_000 });
  await testInfo.attach("completed-export", {
    body: await page.screenshot({ fullPage: true }),
    contentType: "image/png",
  });
  await page.reload();
  await page.getByRole("button", { name: "Exports" }).click();
  await expect(page.locator(".export-history-row").first()).toContainText(
    "completed",
  );
  const download = page.waitForEvent("download");
  await page
    .locator(".export-history-row")
    .first()
    .getByRole("link", { name: "Download" })
    .click();
  expect((await download).suggestedFilename()).toContain(".gif");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  const results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter((item) =>
      ["serious", "critical"].includes(item.impact || ""),
    ),
  ).toEqual([]);
  expect(errors).toEqual([]);
});

test("main views have no serious accessibility violations", async ({
  page,
}) => {
  await page.goto("/");
  let results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter((item) =>
      ["serious", "critical"].includes(item.impact || ""),
    ),
  ).toEqual([]);
  await page.getByRole("button", { name: "History" }).click();
  results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter((item) =>
      ["serious", "critical"].includes(item.impact || ""),
    ),
  ).toEqual([]);
});

const browserConfig = {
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
      supportedSizes: ["auto", "1024x1024"],
      supportedQualities: ["medium"],
      supportedFormats: ["png"],
    },
  ],
  apiKeyConfigured: false,
  mockGeneration: true,
  maxUploadBytes: 20_000_000,
  supportedMediaTypes: ["image/png"],
};
const browserEstimate = {
  pricingVersion: "openai-gpt-image-2-2026-08-02",
  currency: "USD",
  iterations: 2,
  perStepEstimateMicroUsd: 0,
  perStepEstimateUsd: "0.000000",
  totalEstimateMicroUsd: 0,
  totalEstimateUsd: "0.000000",
  minimumEstimateMicroUsd: 0,
  minimumEstimateUsd: "0.000000",
  maximumEstimateMicroUsd: 0,
  maximumEstimateUsd: "0.000000",
  newEstimatedTotalMicroUsd: 0,
  newEstimatedTotalUsd: "0.000000",
  estimateBasis: "mock",
  includesInputTokenEstimate: false,
  assumptions: [],
  warning: "Mock estimate. No provider request will occur.",
  catalog: {
    provider: "openai",
    model: "gpt-image-2",
    version: "openai-gpt-image-2-2026-08-02",
    currency: "USD",
    effectiveDate: "2026-08-02",
    verifiedAt: "2026-08-02",
    sourceNote: "test",
  },
};

function failedBrowserRun() {
  const run = baseBrowserRun();
  return {
    ...run,
    status: "failed",
    steps: [browserStep("failed", 1)],
  };
}

function completedBrowserRun() {
  const run = baseBrowserRun();
  const first = browserStep("completed", 1);
  first.outputArtifactId = "output-1";
  first.errorCode = null;
  first.errorMessage = null;
  first.attempts.push({
    ...first.attempts[0],
    id: "attempt-2",
    attemptNumber: 2,
    status: "succeeded",
    errorCode: null,
    errorMessage: null,
  });
  const second = browserStep("completed", 2);
  second.outputArtifactId = "output-2";
  second.errorCode = null;
  second.errorMessage = null;
  return {
    ...run,
    status: "completed",
    completedIterations: 2,
    completedAt: "2026-08-02T12:00:03Z",
    steps: [first, second],
    artifacts: [run.sourceArtifact, browserArtifact(1), browserArtifact(2)],
  };
}

function baseBrowserRun() {
  const source = {
    id: "source-1",
    runId: "browser-run",
    stepId: null,
    kind: "source",
    displayName: "source.png",
    mediaType: "image/png",
    sizeBytes: 100,
    width: 8,
    height: 6,
    createdAt: "2026-08-02T12:00:00Z",
    url: "data:image/png;base64,iVBORw0KGgo=",
    downloadUrl: "/download/source",
  };
  return {
    id: "browser-run",
    name: "Retry workflow",
    status: "failed",
    sourceFileName: "source.png",
    sourceArtifactId: source.id,
    prompt: "Replicate",
    model: "gpt-image-2",
    requestedIterations: 2,
    completedIterations: 0,
    createdAt: "2026-08-02T12:00:00Z",
    startedAt: "2026-08-02T12:00:00Z",
    completedAt: "2026-08-02T12:00:01Z",
    totalLatencyMs: 1000,
    sourceArtifact: source,
    steps: [],
    artifacts: [source],
  };
}

function browserArtifact(index: number) {
  return {
    ...baseBrowserRun().sourceArtifact,
    id: `output-${index}`,
    stepId: `step-${index}`,
    kind: "generated",
    displayName: `step-${index}.png`,
  };
}

function browserStep(status: "failed" | "completed", index: number) {
  return {
    id: `step-${index}`,
    runId: "browser-run",
    index,
    status,
    inputArtifactId: index === 1 ? "source-1" : `output-${index - 1}`,
    outputArtifactId: null as string | null,
    model: "gpt-image-2",
    promptSnapshot: "Replicate",
    latencyMs: 1000,
    retryCount: 0,
    errorCode: "provider_service" as string | null,
    errorMessage: "Provider failed." as string | null,
    createdAt: "2026-08-02T12:00:00Z",
    startedAt: "2026-08-02T12:00:00Z",
    completedAt: "2026-08-02T12:00:01Z",
    attempts: [
      {
        id: `attempt-${index}-1`,
        stepId: `step-${index}`,
        attemptNumber: 1,
        status: status === "failed" ? "failed" : "succeeded",
        startedAt: "2026-08-02T12:00:00Z",
        completedAt: "2026-08-02T12:00:01Z",
        latencyMs: 1000,
        providerRequestId: null,
        providerStatusCode: status === "failed" ? 500 : 200,
        errorCode: status === "failed" ? "provider_service" : null,
        errorMessage: status === "failed" ? "Provider failed." : null,
        retryDelayMs: null,
        retryReason: null,
      },
    ],
  };
}
