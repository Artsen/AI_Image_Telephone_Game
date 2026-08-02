import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const run = {
  id: "run-1",
  name: "Saved run",
  status: "completed",
  sourceFileName: "fixture.png",
  sourceArtifactId: "source-1",
  prompt: "Replicate",
  model: "gpt-image-2",
  requestedIterations: 1,
  completedIterations: 1,
  createdAt: "2026-08-01T12:00:00Z",
  startedAt: "2026-08-01T12:00:00Z",
  completedAt: "2026-08-01T12:00:01Z",
  totalLatencyMs: 1000,
  sourceArtifact: {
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
  },
  steps: [
    {
      id: "step-1",
      runId: "run-1",
      index: 1,
      status: "completed",
      inputArtifactId: "source-1",
      outputArtifactId: "output-1",
      model: "gpt-image-2",
      promptSnapshot: "Replicate",
      latencyMs: 1000,
      retryCount: 0,
      errorCode: null,
      errorMessage: null,
      createdAt: "2026-08-01T12:00:00Z",
      completedAt: "2026-08-01T12:00:01Z",
    },
  ],
  artifacts: [],
};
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
      if (url.endsWith("/api/runs") && init?.method === "POST")
        return Response.json(run, { status: 201 });
      if (url.endsWith("/api/runs")) return Response.json([]);
      return Response.json(run);
    }),
  );
});

describe("Image Telephone workspace", () => {
  it("shows upload state and model selection", async () => {
    render(<App />);
    expect(await screen.findByText("Choose an image")).toBeInTheDocument();
    expect(await screen.findByLabelText("Image model")).toHaveValue(
      "gpt-image-2",
    );
  });
  it("requires file and API key before starting", async () => {
    render(<App />);
    expect(
      await screen.findByRole("button", { name: "Start generation" }),
    ).toBeDisabled();
    await userEvent.upload(
      screen.getByLabelText("Source image upload"),
      new File(["image"], "image.png", { type: "image/png" }),
    );
    expect(
      screen.getByRole("button", { name: "Start generation" }),
    ).toBeDisabled();
    await userEvent.type(
      screen.getByLabelText("Temporary OpenAI API key"),
      "sk-test",
    );
    expect(
      screen.getByRole("button", { name: "Start generation" }),
    ).toBeEnabled();
  });
  it("renders running then successful result", async () => {
    let resolveRun: (value: Response) => void = () => {};
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/config")) return Response.json(config);
        if (url.endsWith("/api/runs") && init?.method === "POST")
          return new Promise<Response>((resolve) => {
            resolveRun = resolve;
          });
        if (url.endsWith("/api/runs")) return Response.json([]);
        return Response.json(run);
      },
    );
    render(<App />);
    await userEvent.upload(
      await screen.findByLabelText("Source image upload"),
      new File(["image"], "image.png", { type: "image/png" }),
    );
    await userEvent.type(
      screen.getByLabelText("Temporary OpenAI API key"),
      "sk-test",
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Start generation" }),
    );
    expect(screen.getByText("Generating your image")).toBeInTheDocument();
    resolveRun(Response.json(run, { status: 201 }));
    expect(await screen.findByText("Run measurements")).toBeInTheDocument();
  });
  it("renders normalized errors", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/config")) return Response.json(config);
        if (url.endsWith("/api/runs") && init?.method === "POST")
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
        return Response.json([]);
      },
    );
    render(<App />);
    await userEvent.upload(
      await screen.findByLabelText("Source image upload"),
      new File(["image"], "image.png", { type: "image/png" }),
    );
    await userEvent.type(
      screen.getByLabelText("Temporary OpenAI API key"),
      "sk-test",
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Start generation" }),
    );
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Try again later.",
    );
  });
  it("changes and restores theme behavior", async () => {
    render(<App />);
    const control = (
      await screen.findAllByRole("button", {
        name: "Use light theme",
      })
    )[0];
    await userEvent.click(control);
    expect(document.documentElement.dataset.theme).toBe("light");
    expect(localStorage.getItem("image-telephone-theme")).toBe("light");
  });
  it("renders history and reopens a saved run", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL) =>
        String(input).endsWith("/api/config")
          ? Response.json(config)
          : Response.json([run]),
    );
    render(<App />);
    await userEvent.click(
      within(
        await screen.findByRole("navigation", { name: "Primary" }),
      ).getByRole("button", { name: "History" }),
    );
    expect(screen.getByText("Saved run")).toBeInTheDocument();
    await userEvent.click(screen.getByText("Saved run"));
    expect(await screen.findByText("Run measurements")).toBeInTheDocument();
  });
  it("restores the active completed run after refresh", async () => {
    sessionStorage.setItem("image-telephone-run", "run-1");
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL) =>
        String(input).endsWith("/api/config")
          ? Response.json(config)
          : Response.json([run]),
    );
    render(<App />);
    expect(await screen.findByText("Run measurements")).toBeInTheDocument();
  });
  it("rejects invalid API response shapes", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockImplementation(
      async (input: RequestInfo | URL) =>
        String(input).endsWith("/api/config")
          ? Response.json({ defaultModel: 7 })
          : Response.json([]),
    );
    render(<App />);
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent(
        "unexpected response",
      ),
    );
  });
});
