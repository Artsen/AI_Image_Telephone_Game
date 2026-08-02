import { Download, ImageOff, LoaderCircle, Plus } from "lucide-react";
import type { Run } from "@image-telephone/contracts";
import {
  Button,
  EmptyState,
  Metric,
  Notice,
  Panel,
  SectionHeader,
  StatusBadge,
} from "../../components/ui";

export function RunView({
  run,
  running,
  onNew,
}: {
  run: Run | null;
  running: boolean;
  onNew: () => void;
}) {
  if (running)
    return (
      <div className="page centered">
        <LoaderCircle className="spinner" size={34} />
        <h1>Generating your image</h1>
        <p>
          The source is being processed through OpenAI. This can take a minute.
        </p>
      </div>
    );
  if (!run)
    return (
      <div className="page">
        <EmptyState
          icon={<ImageOff size={30} />}
          title="No run selected"
          body="Create a run or reopen one from history."
          action={
            <Button onClick={onNew} icon={<Plus size={17} />}>
              New run
            </Button>
          }
        />
      </div>
    );
  const output = run.artifacts.find((item) => item.kind === "generated");
  const step = run.steps[0];
  return (
    <div className="page">
      <header className="page-header result-header">
        <div>
          <p>Workspace / Run 01</p>
          <h1>{run.name}</h1>
          <span>{new Date(run.createdAt).toLocaleString()}</span>
        </div>
        <div>
          <StatusBadge status={run.status} />
          <Button variant="secondary" onClick={onNew} icon={<Plus size={17} />}>
            New run
          </Button>
        </div>
      </header>
      {run.status === "failed" && (
        <Notice tone="error">
          {step?.errorMessage || "The generation failed."}
        </Notice>
      )}
      <Panel>
        <SectionHeader
          eyebrow="Generation 01"
          title="Original and result"
          action={
            output ? (
              <a className="button button-secondary" href={output.downloadUrl}>
                <Download size={17} />
                Download
              </a>
            ) : undefined
          }
        />
        <div className="image-pair">
          <figure>
            <div className="media-frame">
              <img src={run.sourceArtifact?.url} alt="Original source" />
            </div>
            <figcaption>
              <strong>Original</strong>
              <span>{run.sourceFileName}</span>
            </figcaption>
          </figure>
          <figure>
            <div className="media-frame">
              {output ? (
                <img src={output.url} alt="Generated result" />
              ) : (
                <EmptyState
                  icon={<ImageOff />}
                  title="No output"
                  body="A failed generation does not create an output artifact."
                />
              )}
            </div>
            <figcaption>
              <strong>Generated</strong>
              <span>{output?.displayName ?? "Unavailable"}</span>
            </figcaption>
          </figure>
        </div>
      </Panel>
      <Panel>
        <SectionHeader eyebrow="Telemetry" title="Run measurements" />
        <div className="metrics">
          <Metric label="Model" value={run.model} />
          <Metric label="Status" value={run.status} />
          <Metric label="Duration" value={formatDuration(run.totalLatencyMs)} />
          <Metric label="Retries" value={String(step?.retryCount ?? 0)} />
          <Metric
            label="Original dimensions"
            value={dimensions(run.sourceArtifact)}
          />
          <Metric label="Output dimensions" value={dimensions(output)} />
          <Metric
            label="Original size"
            value={formatBytes(run.sourceArtifact?.sizeBytes)}
          />
          <Metric label="Output size" value={formatBytes(output?.sizeBytes)} />
        </div>
      </Panel>
    </div>
  );
}
function dimensions(value?: { width: number; height: number } | null) {
  return value ? `${value.width} × ${value.height}` : "—";
}
function formatBytes(value?: number) {
  return value === undefined
    ? "—"
    : value < 1024 * 1024
      ? `${Math.round(value / 1024)} KB`
      : `${(value / 1024 / 1024).toFixed(1)} MB`;
}
function formatDuration(value: number | null) {
  return value === null
    ? "—"
    : value < 1000
      ? `${value} ms`
      : `${(value / 1000).toFixed(1)} s`;
}
