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

  it("adds steps to the existing run", async () => {
    const completed = makeRun();
    const continued = makeRun("completed", 5, 5);
    restoreRun(completed);
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/config"))
          return Response.json({ ...config, apiKeyConfigured: true });
        if (url.endsWith("/api/runs") && !init?.method)
          return Response.json([completed]);
        if (url.endsWith("/continue"))
          return Response.json(makeRun("queued", 3, 5), { status: 202 });
        return Response.json(continued);
      },
    );
    render(<App />);
    await screen.findByText("Add another loop");
    const additional = screen.getByLabelText("Additional steps");
    fireEvent.change(additional, { target: { value: "2" } });
    await userEvent.click(screen.getByRole("button", { name: "Add 2 steps" }));
    await waitFor(() =>
      expect(
        screen.getByRole("region", { name: "Run progress" }),
      ).toHaveTextContent("5 of 5 complete"),
    );
    expect(screen.getAllByRole("button", { name: /^Step [1-5]/ })).toHaveLength(
      5,
    );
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
    expect(screen.getByText("Add another loop")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Run history" }),
    ).toBeInTheDocument();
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
