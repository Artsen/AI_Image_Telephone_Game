import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type {
  ExportCapabilities,
  MediaExport,
  Run,
  SequenceProjection,
} from "@image-telephone/contracts";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { ExportsView } from "./ExportsView";

const run = {
  id: "run-1",
  name: "Saved sequence",
  status: "completed",
  lineageId: "lineage-1",
  completedIterations: 2,
  requestedIterations: 2,
  createdAt: "2026-08-03T10:00:00Z",
  artifacts: [],
  steps: [],
} as unknown as Run;

const sequence = {
  scope: "run",
  frames: [
    {
      artifactId: "source-1",
      runId: run.id,
      runName: run.name,
      lineageId: run.lineageId,
      stepIndex: null,
      label: "Source",
      kind: "source",
      operation: null,
      promptSnapshot: null,
      originType: "uploadedImage",
      mediaType: "image/png",
      branchBoundaryBefore: false,
      branchBoundaryLabel: null,
      phaseId: null,
      phaseName: null,
      phaseOrdinal: null,
      phaseStepIndex: null,
      phaseBoundaryBefore: false,
      url: "/source.png",
      width: 800,
      height: 600,
      createdAt: "2026-08-03T10:00:00Z",
    },
    {
      artifactId: "step-1",
      runId: run.id,
      runName: run.name,
      lineageId: run.lineageId,
      stepIndex: 1,
      label: "Step 1",
      kind: "generated",
      operation: "edit",
      promptSnapshot: "Preserve the image",
      originType: "uploadedImage",
      mediaType: "image/webp",
      branchBoundaryBefore: true,
      branchBoundaryLabel: "Branch A",
      phaseId: "phase-1",
      phaseName: "Phase 1",
      phaseOrdinal: 1,
      phaseStepIndex: 1,
      phaseBoundaryBefore: true,
      url: "/step-1.webp",
      width: 1024,
      height: 1024,
      createdAt: "2026-08-03T10:00:01Z",
    },
  ],
  boundaries: [
    {
      afterFrameIndex: 0,
      childRunId: "run-1",
      childRunName: "Branch A",
      sourceLabel: "Source",
    },
  ],
  phaseBoundaries: [
    {
      beforeFrameIndex: 1,
      phaseId: "phase-1",
      phaseName: "Phase 1",
      phaseOrdinal: 1,
    },
  ],
  complete: true,
  warnings: [],
  originType: "uploadedImage",
  firstOperation: "edit",
  includesSourceFrame: true,
  generatedFrameCount: 1,
  driftBaseline: "source",
} satisfies SequenceProjection;

const capabilities = {
  supportedFormats: ["gif", "contactSheet", "sequenceZip"],
  formats: [
    {
      format: "mp4",
      available: false,
      reason: "MP4 export requires local FFmpeg with libx264.",
      maxFrames: 51,
      maxPixelCount: 8_294_400,
      maxDurationMs: 300000,
    },
    ...(["gif", "animatedWebp", "contactSheet", "sequenceZip"] as const).map(
      (format) => ({
        format,
        available: format !== "animatedWebp",
        reason:
          format === "animatedWebp"
            ? "This Pillow build cannot encode animated WebP."
            : null,
        maxFrames: 51,
        maxPixelCount: 2_073_600,
        maxDurationMs: format === "gif" ? 300000 : null,
      }),
    ),
  ],
  mp4Available: false,
  gifAvailable: true,
  animatedWebpAvailable: false,
  contactSheetAvailable: true,
  sequenceZipAvailable: true,
  ffmpegVersion: null,
  h264Encoder: null,
  ffprobeAvailable: false,
  pillowAnimatedWebpSupport: false,
  presets: {
    "720pLandscape": [1280, 720],
    "1080pLandscape": [1920, 1080],
    "1080pPortrait": [1080, 1920],
    square: [1080, 1080],
  },
  defaults: {
    width: 1280,
    height: 720,
    fitMode: "contain",
    backgroundColor: "#111111",
    frameDurationMs: 500,
  },
  warnings: ["MP4 export requires local FFmpeg with libx264."],
  capabilityVersion: "image-telephone-export-capabilities-v1",
  documentationVerifiedAt: "2026-08-03",
} satisfies ExportCapabilities;

function completedExport(): MediaExport {
  return {
    id: "export-1",
    sourceRunId: run.id,
    lineageId: run.lineageId,
    sourceRunNameSnapshot: run.name,
    sourceLineageNameSnapshot: null,
    scope: "run",
    format: "gif",
    status: "completed",
    settings: {
      format: "gif",
      sequenceScope: "run",
      startFrameIndex: 0,
      endFrameIndex: 1,
      resolutionMode: "custom",
      width: 1280,
      height: 720,
      fitMode: "contain",
      backgroundColor: "#111111",
      frameDurationMs: 500,
      firstFrameHoldMs: 1000,
      lastFrameHoldMs: 1500,
      includeFrameLabels: true,
      includeBranchLabels: true,
      includePhaseLabels: true,
      includePromptCaptions: false,
      promptCaptionMaxCharacters: 160,
      outputName: "saved-animation",
      loopCount: 0,
      dithering: true,
      optimizeColors: true,
    },
    settingsSchemaVersion: "image-telephone-export-settings-v1",
    sequenceProjectionVersion: "image-telephone-sequence-v1",
    frameCount: 2,
    durationMs: 3500,
    width: 1280,
    height: 720,
    codec: "gif",
    renderTimeMs: 42,
    encodeTimeMs: 84,
    errorCode: null,
    errorMessage: null,
    createdAt: "2026-08-03T10:01:00Z",
    startedAt: "2026-08-03T10:01:01Z",
    completedAt: "2026-08-03T10:01:02Z",
    frames: [],
    artifact: {
      id: "export-1",
      exportId: "export-1",
      fileName: "saved-animation.gif",
      mediaType: "image/gif",
      sizeBytes: 2048,
      width: 1280,
      height: 720,
      durationMs: 3500,
      frameCount: 2,
      codec: "gif",
      createdAt: "2026-08-03T10:01:02Z",
      downloadUrl: "/api/exports/export-1/download",
      previewUrl: "/api/exports/export-1/content",
    },
    job: null,
    retryAvailable: false,
  };
}

describe("ExportsView", () => {
  beforeEach(() => {
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      value: vi.fn(() => ({
        matches: false,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      })),
    });
    vi.spyOn(api, "exportCapabilities").mockResolvedValue(capabilities);
    vi.spyOn(api, "exports").mockResolvedValue([]);
    vi.spyOn(api, "sequence").mockResolvedValue(sequence);
  });

  afterEach(() => vi.restoreAllMocks());

  it("shows ordered frames, branch markers, and honest disabled capabilities", async () => {
    render(
      <ExportsView runs={[run]} initialRunId={run.id} onOpenRun={vi.fn()} />,
    );
    expect(
      await screen.findByRole("heading", { name: "Exports" }),
    ).toBeInTheDocument();
    expect(
      await screen.findByAltText("Source from Saved sequence"),
    ).toBeInTheDocument();
    expect(screen.getByText("Branch A")).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /MP4 video/i })).toBeDisabled();
    expect(
      screen.getByRole("radio", { name: /Animated WebP/i }),
    ).toBeDisabled();
    expect(screen.getByRole("radio", { name: /Animated GIF/i })).toBeChecked();
  });

  it("calculates timing and requests a shared-renderer preview", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "exportPreview").mockResolvedValue(new Blob(["png"]));
    render(
      <ExportsView runs={[run]} initialRunId={run.id} onOpenRun={vi.fn()} />,
    );
    await screen.findByAltText("Source from Saved sequence");
    expect(screen.getByText("3.5 s")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Preview frame" }));
    await waitFor(() => expect(api.exportPreview).toHaveBeenCalled());
    expect(
      await screen.findByAltText("Rendered preview of Source"),
    ).toBeInTheDocument();
  });

  it("starts a GIF export with the selected immutable range", async () => {
    const user = userEvent.setup();
    const created = completedExport();
    vi.spyOn(api, "createExport").mockResolvedValue(created);
    render(
      <ExportsView runs={[run]} initialRunId={run.id} onOpenRun={vi.fn()} />,
    );
    await screen.findByAltText("Source from Saved sequence");
    await user.click(screen.getByRole("button", { name: "Start export" }));
    await waitFor(() => expect(api.createExport).toHaveBeenCalled());
    expect(api.createExport).toHaveBeenCalledWith(
      run.id,
      expect.objectContaining({
        format: "gif",
        sequenceScope: "run",
        startFrameIndex: 0,
        endFrameIndex: 1,
      }),
    );
    expect(await screen.findByText("saved-animation")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Download" })).toHaveAttribute(
      "href",
      "/api/exports/export-1/download",
    );
  });

  it("replaces animated history previews when reduced motion is requested", async () => {
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      value: vi.fn(() => ({
        matches: true,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      })),
    });
    vi.mocked(api.exports).mockResolvedValue([completedExport()]);
    render(
      <ExportsView runs={[run]} initialRunId={run.id} onOpenRun={vi.fn()} />,
    );
    expect(await screen.findByText("Motion paused")).toBeInTheDocument();
    expect(
      screen.queryByAltText("Preview saved-animation"),
    ).not.toBeInTheDocument();
  });
});
