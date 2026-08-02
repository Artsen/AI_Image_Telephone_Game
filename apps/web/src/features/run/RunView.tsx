import {
  Clock3,
  Download,
  History,
  ImageOff,
  KeyRound,
  LoaderCircle,
  Plus,
  RotateCcw,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { Artifact, Run, RuntimeConfig } from "@image-telephone/contracts";
import { DeleteRunDialog } from "../../components/DeleteRunDialog";
import {
  Button,
  EmptyState,
  Field,
  Metric,
  Notice,
  Panel,
  SectionHeader,
  StatusBadge,
} from "../../components/ui";

const terminalStatuses = new Set(["completed", "failed", "canceled"]);

export function RunView({
  run,
  config,
  temporaryKey,
  busy,
  error,
  onTemporaryKey,
  onContinue,
  onDelete,
  onNew,
  onHistory,
}: {
  run: Run | null;
  config: RuntimeConfig | null;
  temporaryKey: string;
  busy: boolean;
  error: string | null;
  onTemporaryKey: (key: string) => void;
  onContinue: (additionalIterations: number, key: string) => Promise<void>;
  onDelete: (run: Run) => Promise<void>;
  onNew: () => void;
  onHistory: () => void;
}) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [additional, setAdditional] = useState(5);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const generated = useMemo(
    () => run?.artifacts.filter((item) => item.kind === "generated") ?? [],
    [run?.artifacts],
  );
  const newestArtifactId = (generated.at(-1) ?? run?.sourceArtifact)?.id;

  useEffect(() => {
    if (newestArtifactId) setSelectedId(newestArtifactId);
  }, [newestArtifactId]);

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

  const active = run.status === "queued" || run.status === "running";
  const selected =
    run.artifacts.find((item) => item.id === selectedId) ??
    generated.at(-1) ??
    run.sourceArtifact;
  const selectedStep = run.steps.find(
    (step) => step.outputArtifactId === selected?.id,
  );
  const progress = Math.round(
    (run.completedIterations / run.requestedIterations) * 100,
  );
  const failedStep = [...run.steps]
    .reverse()
    .find((step) => step.status === "failed");
  const totalRetries = run.steps.reduce(
    (total, step) => total + step.retryCount,
    0,
  );
  const elapsed =
    active && run.startedAt
      ? Math.max(0, Date.now() - new Date(run.startedAt).getTime())
      : run.totalLatencyMs;
  const canContinue =
    terminalStatuses.has(run.status) &&
    !busy &&
    (!!config?.apiKeyConfigured || !!config?.mockGeneration || !!temporaryKey);

  const confirmDeletion = async () => {
    setDeleting(true);
    try {
      await onDelete(run);
      setConfirmDelete(false);
    } catch {
      // The parent surfaces the normalized API error while the dialog stays open.
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="page run-page">
      <header className="page-header result-header">
        <div>
          <p>Run workspace</p>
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

      {error && <Notice tone="error">{error}</Notice>}
      {run.status === "failed" && (
        <Notice tone="error">
          Step {failedStep?.index ?? run.completedIterations + 1} stopped the
          run: {failedStep?.errorMessage || "The generation failed."}
        </Notice>
      )}

      <section className="run-progress" aria-label="Run progress">
        <div>
          <span>
            {active
              ? `Generating step ${Math.min(run.completedIterations + 1, run.requestedIterations)} of ${run.requestedIterations} / ${run.completedIterations} completed`
              : `Result / ${run.completedIterations} of ${run.requestedIterations} complete`}
          </span>
          <strong>{progress}%</strong>
        </div>
        <div className="progress-track">
          <i style={{ width: `${progress}%` }} />
        </div>
        <small>
          <Clock3 size={14} /> {formatDuration(elapsed)} elapsed
          {active && <LoaderCircle className="spinner" size={14} />}
        </small>
      </section>

      <section className="sequence-section">
        <SectionHeader
          eyebrow={`${run.requestedIterations + 1} frames`}
          title="Telephone sequence"
        />
        <div className="sequence-grid">
          {run.sourceArtifact && (
            <ArtifactTile
              artifact={run.sourceArtifact}
              label="Source"
              status="original"
              selected={selected?.id === run.sourceArtifact.id}
              onSelect={() => setSelectedId(run.sourceArtifact?.id ?? null)}
            />
          )}
          {Array.from({ length: run.requestedIterations }, (_, index) => {
            const stepIndex = index + 1;
            const step = run.steps.find((item) => item.index === stepIndex);
            const artifact = step?.outputArtifactId
              ? run.artifacts.find((item) => item.id === step.outputArtifactId)
              : undefined;
            return artifact ? (
              <ArtifactTile
                key={stepIndex}
                artifact={artifact}
                label={`Step ${stepIndex}`}
                status={step?.status ?? "completed"}
                duration={step?.latencyMs}
                selected={selected?.id === artifact.id}
                onSelect={() => setSelectedId(artifact.id)}
              />
            ) : (
              <div
                className={`sequence-tile sequence-placeholder ${step?.status ?? "queued"}`}
                key={stepIndex}
                aria-label={`Step ${stepIndex} ${step?.status ?? "queued"}`}
              >
                <div>
                  {step?.status === "running" ? (
                    <LoaderCircle className="spinner" size={24} />
                  ) : (
                    <span>{String(stepIndex).padStart(2, "0")}</span>
                  )}
                </div>
                <strong>Step {stepIndex}</strong>
                <small>{step?.errorMessage ?? step?.status ?? "queued"}</small>
              </div>
            );
          })}
        </div>
      </section>

      {selected && (
        <div className="result-layout">
          <Panel className="preview-panel">
            <SectionHeader
              eyebrow={
                selected.kind === "source"
                  ? "Source"
                  : `Step ${selectedStep?.index}`
              }
              title={selected.displayName}
              action={
                <a
                  className="button button-secondary"
                  href={selected.downloadUrl}
                >
                  <Download size={17} /> Download
                </a>
              }
            />
            <div className="preview-frame">
              <img src={selected.url} alt={selected.displayName} />
            </div>
          </Panel>
          <Panel className="telemetry-panel">
            <SectionHeader eyebrow="Telemetry" title="Selected frame" />
            <div className="metrics compact-metrics">
              <Metric label="Model" value={selectedStep?.model ?? "Original"} />
              <Metric label="Dimensions" value={dimensions(selected)} />
              <Metric
                label="File size"
                value={formatBytes(selected.sizeBytes)}
              />
              <Metric
                label="Latency"
                value={formatDuration(selectedStep?.latencyMs ?? null)}
              />
              <Metric
                label="Input artifact"
                value={selectedStep?.inputArtifactId ?? "Source"}
              />
              <Metric
                label="Output artifact"
                value={selectedStep?.outputArtifactId ?? selected.id}
              />
              <Metric label="Total retries" value={String(totalRetries)} />
              <Metric
                label="Run steps"
                value={`${run.completedIterations} / ${run.requestedIterations}`}
              />
              <Metric label="Created" value={formatDate(run.createdAt)} />
              <Metric label="Completed" value={formatDate(run.completedAt)} />
            </div>
          </Panel>
        </div>
      )}

      {terminalStatuses.has(run.status) && (
        <Panel className="continue-panel">
          <SectionHeader eyebrow="Continue run" title="Add another loop" />
          <p>
            The next step starts from the latest successful output
            {generated.length
              ? `, step ${run.completedIterations}`
              : ", the source image"}
            .
          </p>
          <div className="continue-controls">
            <Field label="Additional steps">
              <input
                aria-label="Additional steps"
                type="number"
                min={1}
                max={50}
                value={additional}
                onChange={(event) =>
                  setAdditional(
                    Math.min(50, Math.max(1, Number(event.target.value) || 1)),
                  )
                }
              />
            </Field>
            {!config?.apiKeyConfigured && !config?.mockGeneration && (
              <Field label="Temporary OpenAI API key">
                <div className="key-input">
                  <KeyRound size={17} />
                  <input
                    aria-label="Temporary OpenAI API key"
                    type="password"
                    autoComplete="off"
                    value={temporaryKey}
                    onChange={(event) => onTemporaryKey(event.target.value)}
                    placeholder="sk-..."
                  />
                </div>
              </Field>
            )}
            <Button
              icon={<RotateCcw size={17} />}
              disabled={!canContinue}
              onClick={() => void onContinue(additional, temporaryKey)}
            >
              {busy ? "Queuing..." : `Add ${additional} steps`}
            </Button>
          </div>
        </Panel>
      )}

      <div className="run-actions">
        <Button
          variant="secondary"
          icon={<History size={17} />}
          onClick={onHistory}
        >
          Run history
        </Button>
        <Button
          variant="quiet"
          className="danger-text"
          icon={<Trash2 size={17} />}
          onClick={() => setConfirmDelete(true)}
          disabled={active}
        >
          Delete run
        </Button>
      </div>
      <DeleteRunDialog
        run={confirmDelete ? run : null}
        busy={deleting}
        onCancel={() => setConfirmDelete(false)}
        onConfirm={() => void confirmDeletion()}
      />
    </div>
  );
}

function ArtifactTile({
  artifact,
  label,
  status,
  duration,
  selected,
  onSelect,
}: {
  artifact: Artifact;
  label: string;
  status: string;
  duration?: number | null;
  selected: boolean;
  onSelect: () => void;
}) {
  return (
    <button
      type="button"
      className="sequence-tile"
      aria-pressed={selected}
      onClick={onSelect}
    >
      <div>
        <img src={artifact.url} alt="" />
      </div>
      <strong>{label}</strong>
      <small>
        {status}
        {duration !== undefined && duration !== null
          ? ` / ${formatDuration(duration)}`
          : ` / ${artifact.width} x ${artifact.height}`}
      </small>
    </button>
  );
}

function dimensions(value?: { width: number; height: number } | null) {
  return value ? `${value.width} x ${value.height}` : "-";
}
function formatBytes(value?: number) {
  return value === undefined
    ? "-"
    : value < 1024 * 1024
      ? `${Math.round(value / 1024)} KB`
      : `${(value / 1024 / 1024).toFixed(1)} MB`;
}
function formatDuration(value: number | null) {
  return value === null
    ? "-"
    : value < 1000
      ? `${value} ms`
      : `${(value / 1000).toFixed(1)} s`;
}
function formatDate(value: string | null) {
  return value ? new Date(value).toLocaleString() : "-";
}
