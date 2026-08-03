import {
  Archive,
  Download,
  FileImage,
  Film,
  Images,
  LoaderCircle,
  Play,
  RefreshCw,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type {
  ExportCapabilities,
  ExportFormat,
  ExportSettings,
  MediaExport,
  Run,
  SequenceProjection,
} from "@image-telephone/contracts";
import { api } from "../../api/client";
import {
  Button,
  EmptyState,
  Field,
  Notice,
  Panel,
  SectionHeader,
  StatusBadge,
} from "../../components/ui";

const formatDetails: Record<
  ExportFormat,
  { label: string; description: string; icon: typeof Film }
> = {
  mp4: {
    label: "MP4 video",
    description: "Best for playback and sharing. Requires local FFmpeg.",
    icon: Film,
  },
  gif: {
    label: "Animated GIF",
    description: "Broad compatibility with limited colors and larger files.",
    icon: Play,
  },
  animatedWebp: {
    label: "Animated WebP",
    description: "Efficient animation when Pillow and the viewer support it.",
    icon: Images,
  },
  contactSheet: {
    label: "Contact sheet",
    description: "One static PNG or JPEG overview of the sequence.",
    icon: FileImage,
  },
  sequenceZip: {
    label: "ZIP sequence",
    description:
      "Ordered original or rendered frames with versioned manifests.",
    icon: Archive,
  },
};
const activeStatuses = new Set(["queued", "running"]);

export function ExportsView({
  runs,
  initialRunId,
  onOpenRun,
}: {
  runs: Run[];
  initialRunId: string | null;
  onOpenRun: (run: Run) => void;
}) {
  const [runId, setRunId] = useState(initialRunId ?? runs[0]?.id ?? "");
  const [scope, setScope] = useState<"run" | "lineagePath">("run");
  const [sequence, setSequence] = useState<SequenceProjection | null>(null);
  const [capabilities, setCapabilities] = useState<ExportCapabilities | null>(
    null,
  );
  const [exports, setExports] = useState<MediaExport[]>([]);
  const [format, setFormat] = useState<ExportFormat>("mp4");
  const [range, setRange] = useState<[number, number]>([0, 0]);
  const [resolution, setResolution] = useState("720pLandscape");
  const [width, setWidth] = useState(1280);
  const [height, setHeight] = useState(720);
  const [fitMode, setFitMode] = useState<"contain" | "cover" | "stretch">(
    "contain",
  );
  const [background, setBackground] = useState("#111111");
  const [duration, setDuration] = useState(500);
  const [firstHold, setFirstHold] = useState(1000);
  const [lastHold, setLastHold] = useState(1500);
  const [frameLabels, setFrameLabels] = useState(true);
  const [branchLabels, setBranchLabels] = useState(true);
  const [phaseLabels, setPhaseLabels] = useState(true);
  const [promptCaptions, setPromptCaptions] = useState(false);
  const [outputName, setOutputName] = useState("image-telephone-export");
  const [mp4Quality, setMp4Quality] = useState<"high" | "balanced" | "small">(
    "balanced",
  );
  const [loopCount, setLoopCount] = useState(0);
  const [dithering, setDithering] = useState(true);
  const [optimizeColors, setOptimizeColors] = useState(true);
  const [webpQuality, setWebpQuality] = useState(80);
  const [webpLossless, setWebpLossless] = useState(false);
  const [webpEffort, setWebpEffort] = useState<"fast" | "balanced" | "best">(
    "balanced",
  );
  const [sheetFormat, setSheetFormat] = useState<"png" | "jpeg">("png");
  const [sheetColumns, setSheetColumns] = useState(4);
  const [cellWidth, setCellWidth] = useState(320);
  const [sheetPadding, setSheetPadding] = useState(16);
  const [sheetHeader, setSheetHeader] = useState(true);
  const [zipFrameMode, setZipFrameMode] = useState<"original" | "rendered">(
    "original",
  );
  const [zipTelemetry, setZipTelemetry] = useState(false);
  const [zipContactSheet, setZipContactSheet] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reducedMotion, setReducedMotion] = useState(false);

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReducedMotion(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    void Promise.all([api.exportCapabilities(), api.exports()])
      .then(([nextCapabilities, nextExports]) => {
        setCapabilities(nextCapabilities);
        setExports(nextExports);
        if (!nextCapabilities.mp4Available) {
          const available = nextCapabilities.supportedFormats[0];
          if (available) setFormat(available);
        }
      })
      .catch((caught) => setError(message(caught)));
  }, []);

  useEffect(() => {
    if (!runId) {
      setSequence(null);
      return;
    }
    void api
      .sequence(runId, scope)
      .then((next) => {
        setSequence(next);
        setRange([0, Math.max(0, next.frames.length - 1)]);
      })
      .catch((caught) => setError(message(caught)));
  }, [runId, scope]);

  useEffect(() => {
    if (!exports.some((item) => activeStatuses.has(item.status))) return;
    const timer = window.setInterval(() => {
      void api
        .exports()
        .then(setExports)
        .catch(() => undefined);
    }, 750);
    return () => window.clearInterval(timer);
  }, [exports]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const selectedCount = Math.max(0, range[1] - range[0] + 1);
  const totalDuration = selectedCount * duration + firstHold + lastHold;
  const memory = (width * height * 4) / (1024 * 1024);
  const capability = capabilities?.formats.find(
    (item) => item.format === format,
  );
  const boundaries = useMemo(
    () =>
      new Map(
        sequence?.boundaries.map((item) => [item.afterFrameIndex + 1, item]),
      ),
    [sequence],
  );

  const applyResolution = (value: string) => {
    setResolution(value);
    const preset = capabilities?.presets[value];
    if (preset) {
      setWidth(preset[0]);
      setHeight(preset[1]);
    }
  };

  const preview = async () => {
    if (!runId || !sequence?.frames.length) return;
    setBusy(true);
    setError(null);
    try {
      const blob = await api.exportPreview({
        runId,
        sequenceScope: scope,
        frameOrdinal: range[0],
        resolutionMode:
          resolution === "sourceMaximum" ? "sourceMaximum" : "custom",
        width,
        height,
        fitMode,
        backgroundColor: background,
        includeFrameLabels: frameLabels,
        includeBranchLabels: branchLabels,
        includePhaseLabels: phaseLabels,
        includePromptCaptions: promptCaptions,
        promptCaptionMaxCharacters: 160,
      });
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(blob));
    } catch (caught) {
      setError(message(caught));
    } finally {
      setBusy(false);
    }
  };

  const start = async () => {
    if (!runId || !capability?.available) return;
    setBusy(true);
    setError(null);
    try {
      const base = {
        sequenceScope: scope,
        startFrameIndex: range[0],
        endFrameIndex: range[1],
        resolutionMode:
          resolution === "sourceMaximum" ? "sourceMaximum" : "custom",
        width,
        height,
        fitMode,
        backgroundColor: background,
        frameDurationMs: duration,
        firstFrameHoldMs: firstHold,
        lastFrameHoldMs: lastHold,
        includeFrameLabels: frameLabels,
        includeBranchLabels: branchLabels,
        includePhaseLabels: phaseLabels,
        includePromptCaptions: promptCaptions,
        promptCaptionMaxCharacters: 160,
        outputName,
      } as const;
      let settings: ExportSettings;
      if (format === "mp4")
        settings = { ...base, format, qualityPreset: mp4Quality };
      else if (format === "gif")
        settings = {
          ...base,
          format,
          loopCount,
          dithering,
          optimizeColors,
        };
      else if (format === "animatedWebp")
        settings = {
          ...base,
          format,
          loopCount,
          quality: webpQuality,
          lossless: webpLossless,
          effort: webpEffort,
        };
      else if (format === "contactSheet")
        settings = {
          ...base,
          format,
          outputFormat: sheetFormat,
          columns: sheetColumns,
          cellWidth,
          padding: sheetPadding,
          header: sheetHeader,
          includePromptExcerpts: promptCaptions,
        };
      else
        settings = {
          ...base,
          format,
          frameMode: zipFrameMode,
          includeJsonManifest: true,
          includeCsvManifest: true,
          includeTelemetrySummary: zipTelemetry,
          includeContactSheet: zipContactSheet,
        };
      const created = await api.createExport(runId, settings);
      setExports((items) => [created, ...items]);
    } catch (caught) {
      setError(message(caught));
    } finally {
      setBusy(false);
    }
  };

  if (!runs.length) {
    return (
      <EmptyState
        icon={<Archive size={28} />}
        title="No sequences to export"
        body="Complete at least one frame in a run before creating a media export."
      />
    );
  }

  return (
    <div className="exports-page">
      <header className="page-heading">
        <div>
          <span className="eyebrow">Local media workspace</span>
          <h1>Exports</h1>
          <p>
            Build portable media from the saved order of a run or lineage path.
          </p>
        </div>
      </header>
      {error && <Notice tone="error">{error}</Notice>}

      <section className="export-builder">
        <Panel className="export-source-panel">
          <SectionHeader eyebrow="1 / Source" title="Sequence" />
          <Field label="Source run">
            <select
              value={runId}
              onChange={(event) => setRunId(event.target.value)}
            >
              {runs.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
            </select>
          </Field>
          <fieldset className="segmented-field">
            <legend>Sequence scope</legend>
            <div className="segmented-control">
              {(["run", "lineagePath"] as const).map((value) => (
                <button
                  type="button"
                  key={value}
                  aria-pressed={scope === value}
                  onClick={() => setScope(value)}
                >
                  {value === "run" ? "Current run" : "Lineage path"}
                </button>
              ))}
            </div>
          </fieldset>
          <p className="field-note">
            Run exports include this run&apos;s local sequence. Lineage-path
            exports include the ordered path from the experiment root to this
            branch.
          </p>
          <div
            className="export-frame-strip"
            role="region"
            aria-label="Ordered export frames"
            tabIndex={0}
          >
            {sequence?.frames.map((frame, index) => (
              <div
                className="export-frame-item"
                key={`${frame.artifactId}-${index}`}
              >
                {boundaries.has(index) && (
                  <span className="branch-marker">
                    {boundaries.get(index)?.childRunName}
                  </span>
                )}
                <img
                  src={frame.url}
                  alt={`${frame.label} from ${frame.runName}`}
                />
                <span>{frame.label}</span>
                {frame.phaseBoundaryBefore && frame.phaseName && (
                  <span className="phase-marker">{frame.phaseName}</span>
                )}
              </div>
            ))}
          </div>
          <div className="range-grid">
            <Field
              label={`First frame: ${sequence?.frames[range[0]]?.label ?? "-"}`}
            >
              <input
                type="range"
                min={0}
                max={Math.max(0, (sequence?.frames.length ?? 1) - 1)}
                value={range[0]}
                onChange={(event) =>
                  setRange([
                    Math.min(Number(event.target.value), range[1]),
                    range[1],
                  ])
                }
              />
            </Field>
            <Field
              label={`Last frame: ${sequence?.frames[range[1]]?.label ?? "-"}`}
            >
              <input
                type="range"
                min={0}
                max={Math.max(0, (sequence?.frames.length ?? 1) - 1)}
                value={range[1]}
                onChange={(event) =>
                  setRange([
                    range[0],
                    Math.max(Number(event.target.value), range[0]),
                  ])
                }
              />
            </Field>
          </div>
          {(sequence?.phaseBoundaries.length ?? 0) > 0 && (
            <div
              className="phase-range-markers"
              aria-label="Phase export ranges"
            >
              {sequence?.phaseBoundaries.map((boundary, index) => {
                const next =
                  sequence.phaseBoundaries[index + 1]?.beforeFrameIndex;
                return (
                  <Button
                    variant="quiet"
                    key={boundary.phaseId}
                    onClick={() =>
                      setRange([
                        boundary.beforeFrameIndex,
                        Math.max(
                          boundary.beforeFrameIndex,
                          (next ?? sequence.frames.length) - 1,
                        ),
                      ])
                    }
                  >
                    {boundary.phaseName}
                  </Button>
                );
              })}
            </div>
          )}
        </Panel>

        <Panel className="export-settings-panel">
          <SectionHeader eyebrow="2 / Output" title="Format and rendering" />
          <div
            className="format-grid"
            role="radiogroup"
            aria-label="Export format"
          >
            {(Object.keys(formatDetails) as ExportFormat[]).map((value) => {
              const details = formatDetails[value];
              const available = capabilities?.formats.find(
                (item) => item.format === value,
              );
              const Icon = details.icon;
              return (
                <button
                  type="button"
                  role="radio"
                  aria-checked={format === value}
                  aria-disabled={available?.available === false}
                  disabled={available?.available === false}
                  key={value}
                  onClick={() => setFormat(value)}
                  title={available?.reason ?? undefined}
                >
                  <Icon size={20} />
                  <strong>{details.label}</strong>
                  <span>
                    {available?.available === false
                      ? available.reason
                      : details.description}
                  </span>
                </button>
              );
            })}
          </div>
          {format === "gif" && (
            <Notice tone="warning">
              GIF uses a limited color palette and may be considerably larger
              than MP4 or animated WebP.
            </Notice>
          )}
          <div className="settings-grid">
            <Field label="Resolution">
              <select
                value={resolution}
                onChange={(event) => applyResolution(event.target.value)}
              >
                <option value="sourceMaximum">Source maximum</option>
                <option value="720pLandscape">1280 x 720</option>
                <option value="1080pLandscape">1920 x 1080</option>
                <option value="1080pPortrait">1080 x 1920</option>
                <option value="square">1080 x 1080</option>
                <option value="custom">Custom</option>
              </select>
            </Field>
            <Field
              label="Fit mode"
              hint={
                fitMode === "stretch"
                  ? "Stretch may alter aspect ratio."
                  : undefined
              }
            >
              <select
                value={fitMode}
                onChange={(event) =>
                  setFitMode(event.target.value as typeof fitMode)
                }
              >
                <option value="contain">Contain</option>
                <option value="cover">Cover</option>
                <option value="stretch">Stretch</option>
              </select>
            </Field>
            {resolution === "custom" && (
              <>
                <Field label="Width">
                  <input
                    type="number"
                    min={64}
                    max={3840}
                    value={width}
                    onChange={(event) => setWidth(Number(event.target.value))}
                  />
                </Field>
                <Field label="Height">
                  <input
                    type="number"
                    min={64}
                    max={3840}
                    value={height}
                    onChange={(event) => setHeight(Number(event.target.value))}
                  />
                </Field>
              </>
            )}
            <Field label="Background color">
              <span className="color-field">
                <input
                  type="color"
                  value={background}
                  onChange={(event) => setBackground(event.target.value)}
                />
                <input
                  aria-label="Background color hex"
                  value={background}
                  pattern="#[0-9A-Fa-f]{6}"
                  onChange={(event) => setBackground(event.target.value)}
                />
              </span>
            </Field>
            <Field label="Output name">
              <input
                value={outputName}
                maxLength={120}
                onChange={(event) => setOutputName(event.target.value)}
              />
            </Field>
          </div>
          {format !== "contactSheet" && format !== "sequenceZip" && (
            <div className="settings-grid">
              <Field label="Frame duration (ms)">
                <input
                  type="number"
                  min={100}
                  max={10000}
                  value={duration}
                  onChange={(event) => setDuration(Number(event.target.value))}
                />
              </Field>
              <Field label="First-frame hold (ms)">
                <input
                  type="number"
                  min={0}
                  max={30000}
                  value={firstHold}
                  onChange={(event) => setFirstHold(Number(event.target.value))}
                />
              </Field>
              <Field label="Last-frame hold (ms)">
                <input
                  type="number"
                  min={0}
                  max={30000}
                  value={lastHold}
                  onChange={(event) => setLastHold(Number(event.target.value))}
                />
              </Field>
            </div>
          )}
          <FormatSettings
            format={format}
            mp4Quality={mp4Quality}
            setMp4Quality={setMp4Quality}
            loopCount={loopCount}
            setLoopCount={setLoopCount}
            dithering={dithering}
            setDithering={setDithering}
            optimizeColors={optimizeColors}
            setOptimizeColors={setOptimizeColors}
            webpQuality={webpQuality}
            setWebpQuality={setWebpQuality}
            webpLossless={webpLossless}
            setWebpLossless={setWebpLossless}
            webpEffort={webpEffort}
            setWebpEffort={setWebpEffort}
            sheetFormat={sheetFormat}
            setSheetFormat={setSheetFormat}
            sheetColumns={sheetColumns}
            setSheetColumns={setSheetColumns}
            cellWidth={cellWidth}
            setCellWidth={setCellWidth}
            sheetPadding={sheetPadding}
            setSheetPadding={setSheetPadding}
            sheetHeader={sheetHeader}
            setSheetHeader={setSheetHeader}
            zipFrameMode={zipFrameMode}
            setZipFrameMode={setZipFrameMode}
            zipTelemetry={zipTelemetry}
            setZipTelemetry={setZipTelemetry}
            zipContactSheet={zipContactSheet}
            setZipContactSheet={setZipContactSheet}
          />
          <div className="toggle-grid">
            <label>
              <input
                type="checkbox"
                checked={frameLabels}
                onChange={(event) => setFrameLabels(event.target.checked)}
              />{" "}
              Frame labels
            </label>
            <label>
              <input
                type="checkbox"
                checked={branchLabels}
                onChange={(event) => setBranchLabels(event.target.checked)}
              />{" "}
              Branch labels
            </label>
            <label className="check-row">
              <input
                type="checkbox"
                checked={phaseLabels}
                onChange={(event) => setPhaseLabels(event.target.checked)}
              />
              Phase labels
            </label>
            <label>
              <input
                type="checkbox"
                checked={promptCaptions}
                onChange={(event) => setPromptCaptions(event.target.checked)}
              />{" "}
              Prompt captions
            </label>
          </div>
        </Panel>

        <Panel className="export-summary-panel">
          <SectionHeader eyebrow="3 / Review" title="Export summary" />
          <dl className="export-summary">
            <div>
              <dt>Scope</dt>
              <dd>{scope === "run" ? "Current run" : "Lineage path"}</dd>
            </div>
            <div>
              <dt>Frames</dt>
              <dd>{selectedCount}</dd>
            </div>
            <div>
              <dt>Dimensions</dt>
              <dd>
                {width} x {height}
              </dd>
            </div>
            <div>
              <dt>Fit</dt>
              <dd>{fitMode}</dd>
            </div>
            <div>
              <dt>Duration</dt>
              <dd>
                {format === "contactSheet" || format === "sequenceZip"
                  ? "Static"
                  : `${(totalDuration / 1000).toFixed(1)} s`}
              </dd>
            </div>
            <div>
              <dt>Decoded working set</dt>
              <dd>About {memory.toFixed(1)} MB per frame</dd>
            </div>
            <div>
              <dt>Provider activity</dt>
              <dd>None</dd>
            </div>
          </dl>
          {promptCaptions && (
            <Notice tone="warning">
              Prompt text will be visibly embedded in rendered outputs.
            </Notice>
          )}
          {previewUrl && (
            <img
              className="export-preview"
              src={previewUrl}
              alt={`Rendered preview of ${sequence?.frames[range[0]]?.label ?? "selected frame"}`}
            />
          )}
          <div className="export-actions">
            <Button
              variant="secondary"
              icon={<Images size={17} />}
              disabled={busy}
              onClick={() => void preview()}
            >
              Preview frame
            </Button>
            <Button
              icon={
                busy ? (
                  <LoaderCircle className="spin" size={17} />
                ) : (
                  <Play size={17} />
                )
              }
              disabled={
                busy ||
                !capability?.available ||
                selectedCount <
                  (format === "contactSheet" || format === "sequenceZip"
                    ? 1
                    : 2)
              }
              onClick={() => void start()}
            >
              Start export
            </Button>
          </div>
        </Panel>
      </section>

      <Panel className="export-history-panel">
        <SectionHeader
          eyebrow={`${exports.length} saved`}
          title="Export history"
        />
        {!exports.length ? (
          <p className="field-note">
            Completed and interrupted exports will appear here.
          </p>
        ) : (
          <div className="export-history-list">
            {exports.map((item) => (
              <article className="export-history-row" key={item.id}>
                <ExportPreview item={item} reducedMotion={reducedMotion} />
                <div className="export-history-copy">
                  <div>
                    <strong>{item.settings.outputName}</strong>
                    <StatusBadge status={item.status} />
                  </div>
                  <span>
                    {formatDetails[item.format].label} ·{" "}
                    {item.sourceRunNameSnapshot}
                    {item.sourceRunId ? "" : " (source deleted)"}
                  </span>
                  <span>
                    {item.frameCount} frames ·{" "}
                    {item.width && item.height
                      ? `${item.width} x ${item.height}`
                      : "Original dimensions"}
                    {item.artifact
                      ? ` · ${formatBytes(item.artifact.sizeBytes)}`
                      : ""}
                  </span>
                  {item.job && activeStatuses.has(item.status) && (
                    <div className="export-progress" aria-live="polite">
                      <progress value={item.job.progressPercent} max={100} />
                      <span>
                        {item.job.stage} · {item.job.completedItems}/
                        {item.job.totalItems} frames ·{" "}
                        {item.job.progressPercent}%
                      </span>
                    </div>
                  )}
                  {item.errorMessage && (
                    <span className="error-text">{item.errorMessage}</span>
                  )}
                </div>
                <div className="export-history-actions">
                  {item.sourceRunId &&
                    runs.some((run) => run.id === item.sourceRunId) && (
                      <Button
                        variant="quiet"
                        onClick={() => {
                          const source = runs.find(
                            (run) => run.id === item.sourceRunId,
                          );
                          if (source) onOpenRun(source);
                        }}
                      >
                        Open run
                      </Button>
                    )}
                  {item.artifact && (
                    <a
                      className="button button-secondary"
                      href={item.artifact.downloadUrl}
                      download
                    >
                      <Download size={16} />
                      Download
                    </a>
                  )}
                  {activeStatuses.has(item.status) && (
                    <Button
                      variant="quiet"
                      icon={<X size={16} />}
                      onClick={() =>
                        void api
                          .cancelExport(item.id)
                          .then((updated) =>
                            setExports((items) =>
                              items.map((value) =>
                                value.id === updated.id ? updated : value,
                              ),
                            ),
                          )
                          .catch((caught) => setError(message(caught)))
                      }
                    >
                      Cancel
                    </Button>
                  )}
                  {item.retryAvailable && (
                    <Button
                      variant="quiet"
                      icon={<RefreshCw size={16} />}
                      onClick={() =>
                        void api
                          .retryExport(item.id)
                          .then((updated) =>
                            setExports((items) =>
                              items.map((value) =>
                                value.id === updated.id ? updated : value,
                              ),
                            ),
                          )
                          .catch((caught) => setError(message(caught)))
                      }
                    >
                      Retry
                    </Button>
                  )}
                  {!activeStatuses.has(item.status) && (
                    <Button
                      variant="quiet"
                      icon={<Trash2 size={16} />}
                      onClick={() =>
                        void api
                          .deleteExport(item.id)
                          .then(() =>
                            setExports((items) =>
                              items.filter((value) => value.id !== item.id),
                            ),
                          )
                          .catch((caught) => setError(message(caught)))
                      }
                    >
                      Delete
                    </Button>
                  )}
                </div>
              </article>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}

function ExportPreview({
  item,
  reducedMotion,
}: {
  item: MediaExport;
  reducedMotion: boolean;
}) {
  const url = item.artifact?.previewUrl;
  if (!url)
    return (
      <span className="export-package-preview">
        <Archive size={24} />
      </span>
    );
  if (item.format === "mp4")
    return (
      <video
        src={url}
        controls
        preload="metadata"
        aria-label={`Preview ${item.settings.outputName}`}
      />
    );
  if (
    (item.format === "gif" || item.format === "animatedWebp") &&
    reducedMotion
  )
    return (
      <span className="export-package-preview">
        <FileImage size={24} />
        <small>Motion paused</small>
      </span>
    );
  return <img src={url} alt={`Preview ${item.settings.outputName}`} />;
}

function FormatSettings({
  format,
  mp4Quality,
  setMp4Quality,
  loopCount,
  setLoopCount,
  dithering,
  setDithering,
  optimizeColors,
  setOptimizeColors,
  webpQuality,
  setWebpQuality,
  webpLossless,
  setWebpLossless,
  webpEffort,
  setWebpEffort,
  sheetFormat,
  setSheetFormat,
  sheetColumns,
  setSheetColumns,
  cellWidth,
  setCellWidth,
  sheetPadding,
  setSheetPadding,
  sheetHeader,
  setSheetHeader,
  zipFrameMode,
  setZipFrameMode,
  zipTelemetry,
  setZipTelemetry,
  zipContactSheet,
  setZipContactSheet,
}: {
  format: ExportFormat;
  mp4Quality: "high" | "balanced" | "small";
  setMp4Quality: (value: "high" | "balanced" | "small") => void;
  loopCount: number;
  setLoopCount: (value: number) => void;
  dithering: boolean;
  setDithering: (value: boolean) => void;
  optimizeColors: boolean;
  setOptimizeColors: (value: boolean) => void;
  webpQuality: number;
  setWebpQuality: (value: number) => void;
  webpLossless: boolean;
  setWebpLossless: (value: boolean) => void;
  webpEffort: "fast" | "balanced" | "best";
  setWebpEffort: (value: "fast" | "balanced" | "best") => void;
  sheetFormat: "png" | "jpeg";
  setSheetFormat: (value: "png" | "jpeg") => void;
  sheetColumns: number;
  setSheetColumns: (value: number) => void;
  cellWidth: number;
  setCellWidth: (value: number) => void;
  sheetPadding: number;
  setSheetPadding: (value: number) => void;
  sheetHeader: boolean;
  setSheetHeader: (value: boolean) => void;
  zipFrameMode: "original" | "rendered";
  setZipFrameMode: (value: "original" | "rendered") => void;
  zipTelemetry: boolean;
  setZipTelemetry: (value: boolean) => void;
  zipContactSheet: boolean;
  setZipContactSheet: (value: boolean) => void;
}) {
  if (format === "mp4") {
    return (
      <Field label="MP4 quality">
        <select
          value={mp4Quality}
          onChange={(event) =>
            setMp4Quality(event.target.value as typeof mp4Quality)
          }
        >
          <option value="high">High</option>
          <option value="balanced">Balanced</option>
          <option value="small">Small file</option>
        </select>
      </Field>
    );
  }
  if (format === "gif") {
    return (
      <div className="settings-grid">
        <Field label="Loop count" hint="0 loops forever">
          <input
            type="number"
            min={0}
            max={100}
            value={loopCount}
            onChange={(event) => setLoopCount(Number(event.target.value))}
          />
        </Field>
        <div className="toggle-grid">
          <label>
            <input
              type="checkbox"
              checked={dithering}
              onChange={(event) => setDithering(event.target.checked)}
            />{" "}
            Dithering
          </label>
          <label>
            <input
              type="checkbox"
              checked={optimizeColors}
              onChange={(event) => setOptimizeColors(event.target.checked)}
            />{" "}
            Optimize colors
          </label>
        </div>
      </div>
    );
  }
  if (format === "animatedWebp") {
    return (
      <div className="settings-grid">
        <Field label={`Quality: ${webpQuality}`}>
          <input
            type="range"
            min={0}
            max={100}
            value={webpQuality}
            onChange={(event) => setWebpQuality(Number(event.target.value))}
          />
        </Field>
        <Field label="Encoding effort">
          <select
            value={webpEffort}
            onChange={(event) =>
              setWebpEffort(event.target.value as typeof webpEffort)
            }
          >
            <option value="fast">Fast</option>
            <option value="balanced">Balanced</option>
            <option value="best">Best</option>
          </select>
        </Field>
        <Field label="Loop count" hint="0 loops forever">
          <input
            type="number"
            min={0}
            max={100}
            value={loopCount}
            onChange={(event) => setLoopCount(Number(event.target.value))}
          />
        </Field>
        <label className="inline-toggle">
          <input
            type="checkbox"
            checked={webpLossless}
            onChange={(event) => setWebpLossless(event.target.checked)}
          />{" "}
          Lossless WebP
        </label>
      </div>
    );
  }
  if (format === "contactSheet") {
    return (
      <div className="settings-grid">
        <Field label="Sheet format">
          <select
            value={sheetFormat}
            onChange={(event) =>
              setSheetFormat(event.target.value as typeof sheetFormat)
            }
          >
            <option value="png">PNG</option>
            <option value="jpeg">JPEG</option>
          </select>
        </Field>
        <Field label="Columns">
          <input
            type="number"
            min={2}
            max={8}
            value={sheetColumns}
            onChange={(event) => setSheetColumns(Number(event.target.value))}
          />
        </Field>
        <Field label="Cell width">
          <input
            type="number"
            min={96}
            max={1024}
            value={cellWidth}
            onChange={(event) => setCellWidth(Number(event.target.value))}
          />
        </Field>
        <Field label="Padding">
          <input
            type="number"
            min={0}
            max={64}
            value={sheetPadding}
            onChange={(event) => setSheetPadding(Number(event.target.value))}
          />
        </Field>
        <label className="inline-toggle">
          <input
            type="checkbox"
            checked={sheetHeader}
            onChange={(event) => setSheetHeader(event.target.checked)}
          />{" "}
          Include header
        </label>
      </div>
    );
  }
  return (
    <div className="settings-grid">
      <Field label="ZIP frame mode">
        <select
          value={zipFrameMode}
          onChange={(event) =>
            setZipFrameMode(event.target.value as typeof zipFrameMode)
          }
        >
          <option value="original">Original source bytes</option>
          <option value="rendered">Normalized PNG frames</option>
        </select>
      </Field>
      <div className="toggle-grid">
        <label>
          <input
            type="checkbox"
            checked={zipTelemetry}
            onChange={(event) => setZipTelemetry(event.target.checked)}
          />{" "}
          Telemetry summary
        </label>
        <label>
          <input
            type="checkbox"
            checked={zipContactSheet}
            onChange={(event) => setZipContactSheet(event.target.checked)}
          />{" "}
          Contact sheet
        </label>
      </div>
    </div>
  );
}

function formatBytes(value: number) {
  return value >= 1024 * 1024
    ? `${(value / (1024 * 1024)).toFixed(1)} MB`
    : `${Math.max(1, Math.round(value / 1024))} KB`;
}

function message(error: unknown) {
  return error instanceof Error ? error.message : "The export request failed.";
}
