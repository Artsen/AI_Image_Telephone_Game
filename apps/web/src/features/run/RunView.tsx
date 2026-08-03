import {
  Clock3,
  Download,
  Clipboard,
  FileJson,
  FileSpreadsheet,
  History,
  ImageOff,
  KeyRound,
  LoaderCircle,
  Plus,
  RotateCcw,
  Scale,
  Square,
  Film,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type {
  Artifact,
  CostEstimate,
  Run,
  RunTelemetry,
  RuntimeConfig,
} from "@image-telephone/contracts";
import { api } from "../../api/client";
import { DeleteRunDialog } from "../../components/DeleteRunDialog";
import { PromptImprover } from "../../components/PromptImprover";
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
  onAddPhase,
  onStop,
  onRetry,
  onDelete,
  onNew,
  onHistory,
  onCompare,
  onExport,
}: {
  run: Run | null;
  config: RuntimeConfig | null;
  temporaryKey: string;
  busy: boolean;
  error: string | null;
  onTemporaryKey: (key: string) => void;
  onAddPhase: (
    name: string,
    prompt: string,
    steps: number,
    key: string,
    promptImprovementId?: string,
  ) => Promise<void>;
  onStop: () => Promise<void>;
  onRetry: (stepIndex: number, key: string) => Promise<void>;
  onDelete: (run: Run) => Promise<void>;
  onNew: () => void;
  onHistory: () => void;
  onCompare: () => void;
  onExport: () => void;
}) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [additional, setAdditional] = useState(5);
  const [phaseName, setPhaseName] = useState("Next phase");
  const [phasePrompt, setPhasePrompt] = useState("");
  const [phaseImprovementId, setPhaseImprovementId] = useState<string>();
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [continuationEstimate, setContinuationEstimate] =
    useState<CostEstimate | null>(null);
  const [telemetry, setTelemetry] = useState<RunTelemetry | null>(null);
  const [budgetMode, setBudgetMode] = useState<"keep" | "update" | "remove">(
    "keep",
  );
  const [budgetValue, setBudgetValue] = useState("");
  const generated = useMemo(
    () => run?.artifacts.filter((item) => item.kind === "generated") ?? [],
    [run?.artifacts],
  );
  const newestArtifactId = (generated.at(-1) ?? run?.sourceArtifact)?.id;

  useEffect(() => {
    if (run && !phasePrompt) setPhasePrompt(run.iterationPrompt);
  }, [phasePrompt, run]);

  useEffect(() => {
    if (newestArtifactId) setSelectedId(newestArtifactId);
  }, [newestArtifactId]);
  useEffect(() => {
    if (!run) return;
    void api
      .telemetry(run.id)
      .then(setTelemetry)
      .catch(() => setTelemetry(null));
  }, [run]);
  useEffect(() => {
    if (!run || !terminalStatuses.has(run.status)) return;
    const timeout = window.setTimeout(() => {
      void api
        .costEstimate({
          model: run.model,
          size: run.size,
          quality: run.quality,
          iterations: additional,
          completedCostMicroUsd: run.estimatedCostMicroUsd,
        })
        .then(setContinuationEstimate)
        .catch(() => setContinuationEstimate(null));
    }, 250);
    return () => window.clearTimeout(timeout);
  }, [additional, run]);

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
          <Button
            variant="secondary"
            onClick={onExport}
            icon={<Film size={17} />}
          >
            Export
          </Button>
          <Button variant="secondary" onClick={onNew} icon={<Plus size={17} />}>
            New run
          </Button>
        </div>
      </header>

      {error && <Notice tone="error">{error}</Notice>}
      {run.status === "failed" && (
        <Notice tone="error">
          Step {failedStep?.index ?? run.completedIterations + 1} stopped the
          run: {failedStep?.errorMessage || "The generation failed."}{" "}
          {failedStep && (
            <>
              <Button
                variant="secondary"
                disabled={!canContinue}
                onClick={() => void onRetry(failedStep.index, temporaryKey)}
                icon={<RotateCcw size={16} />}
              >
                Retry iteration {failedStep.index}
              </Button>
              <details className="attempt-history failed-attempts">
                <summary>
                  Attempt history ({failedStep.attempts.length})
                </summary>
                {failedStep.attempts.map((attempt) => (
                  <div className="attempt-row" key={attempt.id}>
                    <strong>Attempt {attempt.attemptNumber}</strong>
                    <StatusBadge status={attempt.status} />
                    <span>{formatDuration(attempt.latencyMs)}</span>
                    <span>{attempt.providerRequestId ?? "No request ID"}</span>
                    {attempt.errorMessage && (
                      <span>{attempt.errorMessage}</span>
                    )}
                  </div>
                ))}
              </details>
            </>
          )}
        </Notice>
      )}
      {run.stopReason === "estimatedBudgetReached" && (
        <Notice tone="warning">
          Run stopped before the next step because the estimated spending limit
          was reached.
        </Notice>
      )}
      {run.stopReason === "userRequested" && run.status === "canceled" && (
        <Notice>
          Run stopped after preserving the latest completed image.
        </Notice>
      )}

      <section
        className="run-progress"
        aria-label="Run progress"
        aria-live="polite"
      >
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

      <section className="run-control-strip" aria-label="Run controls">
        <Metric label="Estimated run cost" value={usd(run.estimatedCostUsd)} />
        <Metric
          label="Estimated spending limit"
          value={
            run.estimatedBudgetUsd ? usd(run.estimatedBudgetUsd) : "No limit"
          }
        />
        <Metric
          label="Remaining steps"
          value={String(run.requestedIterations - run.completedIterations)}
        />
        <Metric
          label="Current attempt"
          value={currentAttempt(run) ?? (active ? "Starting" : "None")}
        />
        {active && (
          <Button
            variant="secondary"
            icon={<Square size={16} />}
            disabled={busy || !!run.stopRequestedAt}
            onClick={() => void onStop()}
            aria-label={
              run.status === "queued"
                ? "Cancel queued run"
                : "Stop after current step"
            }
          >
            {run.stopRequestedAt
              ? "Stopping after current step"
              : run.status === "queued"
                ? "Cancel queued run"
                : "Stop after current step"}
          </Button>
        )}
        {run.stopRequestedAt && run.status === "running" && (
          <p>
            Stopping after the current image finishes. No additional steps will
            start.
          </p>
        )}
      </section>

      <section className="sequence-section">
        <SectionHeader
          eyebrow={`${run.requestedIterations + (run.sourceArtifact ? 1 : 0)} frames`}
          title="Telephone sequence"
        />
        <div className="phase-timeline" aria-label="Prompt phase timeline">
          {run.phases.map((phase) => (
            <div className={`phase-summary ${phase.status}`} key={phase.id}>
              <span>{phase.ordinal}</span>
              <div>
                <strong>{phase.name}</strong>
                <small>
                  {phase.completedSteps} / {phase.requestedSteps} steps
                </small>
              </div>
              <StatusBadge status={phase.status} />
            </div>
          ))}
        </div>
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
            const phase = run.phases.find(
              (item) =>
                stepIndex >= item.startStepIndex &&
                stepIndex <= item.endStepIndex,
            );
            const artifact = step?.outputArtifactId
              ? run.artifacts.find((item) => item.id === step.outputArtifactId)
              : undefined;
            const tile = artifact ? (
              <ArtifactTile
                key={stepIndex}
                artifact={artifact}
                label={
                  stepIndex === 1 && run.originType === "textPrompt"
                    ? "First generated frame"
                    : `Step ${stepIndex}`
                }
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
            return (
              <div className="sequence-phase-group" key={stepIndex}>
                {phase?.startStepIndex === stepIndex && (
                  <div className="phase-boundary">
                    <strong>{phase.name}</strong>
                    <span>{phase.requestedSteps} steps</span>
                  </div>
                )}
                {tile}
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
              <Metric
                label="Operation"
                value={selectedStep?.operation ?? "Source"}
              />
              <Metric
                label="Resolved model"
                value={selectedStep?.resolvedModel ?? "Not returned"}
              />
              <Metric label="Quality" value={selectedStep?.quality ?? "-"} />
              <Metric
                label="Requested size"
                value={selectedStep?.size ?? "-"}
              />
              <Metric
                label="Output format"
                value={selectedStep?.outputFormat ?? "-"}
              />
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
                value={selectedStep?.inputArtifactId ?? "No image input"}
              />
              <Metric
                label="Output artifact"
                value={selectedStep?.outputArtifactId ?? selected.id}
              />
              <Metric label="Total retries" value={String(totalRetries)} />
              <Metric
                label="Run attempts"
                value={String(telemetry?.totalAttempts ?? 0)}
              />
              <Metric
                label="Attempt count"
                value={String(selectedStep?.attempts.length ?? 0)}
              />
              <Metric
                label="Estimated step cost"
                value={
                  selectedStep?.estimatedCostUsd
                    ? usd(selectedStep.estimatedCostUsd)
                    : "Unavailable"
                }
              />
              <Metric
                label="Cost basis"
                value={costBasis(selectedStep?.costBasis)}
              />
              <Metric
                label="Provider-reported usage"
                value={usageLabel(selectedStep)}
              />
              <Metric
                label="Run steps"
                value={`${run.completedIterations} / ${run.requestedIterations}`}
              />
              <Metric label="Created" value={formatDate(run.createdAt)} />
              <Metric label="Completed" value={formatDate(run.completedAt)} />
            </div>
            {selectedStep && (
              <>
                <div className="request-id-row">
                  <span>Provider request ID</span>
                  <code>
                    {selectedStep.providerRequestId ?? "Not returned"}
                  </code>
                  {selectedStep.providerRequestId && (
                    <Button
                      variant="quiet"
                      aria-label="Copy provider request ID"
                      onClick={() =>
                        void navigator.clipboard.writeText(
                          selectedStep.providerRequestId ?? "",
                        )
                      }
                      icon={<Clipboard size={15} />}
                    >
                      Copy
                    </Button>
                  )}
                </div>
                <details className="attempt-history">
                  <summary>
                    Attempt history ({selectedStep.attempts.length})
                  </summary>
                  {selectedStep.attempts.map((attempt) => (
                    <div className="attempt-row" key={attempt.id}>
                      <strong>Attempt {attempt.attemptNumber}</strong>
                      <StatusBadge status={attempt.status} />
                      <span>{formatDuration(attempt.latencyMs)}</span>
                      <span>
                        {attempt.providerRequestId ?? "No request ID"}
                      </span>
                      {attempt.retryReason && (
                        <span>
                          {attempt.retryReason} / {attempt.retryDelayMs ?? 0} ms
                          delay
                        </span>
                      )}
                      {attempt.errorMessage && (
                        <span>{attempt.errorMessage}</span>
                      )}
                    </div>
                  ))}
                </details>
                <details className="prompt-snapshot">
                  <summary>Prompt snapshot</summary>
                  <p>{selectedStep.promptSnapshot}</p>
                </details>
              </>
            )}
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
          {continuationEstimate && (
            <div className="continuation-estimate" aria-live="polite">
              <span>Current estimated cost: {usd(run.estimatedCostUsd)}</span>
              <span>
                {additional} additional steps:{" "}
                {formatEstimate(continuationEstimate)}
              </span>
              <strong>
                New estimated total:{" "}
                {usd(continuationEstimate.newEstimatedTotalUsd)}
              </strong>
            </div>
          )}
          <div className="continue-controls">
            <Field label="Phase name">
              <input
                maxLength={100}
                value={phaseName}
                onChange={(event) => setPhaseName(event.target.value)}
              />
            </Field>
            <Field label="Relative edit prompt">
              <textarea
                rows={5}
                maxLength={4000}
                value={phasePrompt}
                onChange={(event) => setPhasePrompt(event.target.value)}
              />
            </Field>
            <PromptImprover
              value={phasePrompt}
              purpose="iterationEdit"
              apiKey={temporaryKey}
              disabled={!config?.promptAssistant.available}
              context={{
                runId: run.id,
                artifactId: newestArtifactId,
                includeImage: Boolean(newestArtifactId),
              }}
              onAccept={(prompt, improvementId) => {
                setPhasePrompt(prompt);
                setPhaseImprovementId(improvementId);
              }}
            />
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
            <Field label="Estimated spending limit">
              <select
                aria-label="Continuation budget action"
                value={budgetMode}
                onChange={(event) =>
                  setBudgetMode(event.target.value as typeof budgetMode)
                }
              >
                <option value="keep">Keep current limit</option>
                <option value="update">Set or increase limit</option>
                <option value="remove">Remove limit</option>
              </select>
            </Field>
            {budgetMode === "update" && (
              <Field label="New estimated spending limit (USD)">
                <input
                  aria-label="New estimated spending limit"
                  inputMode="decimal"
                  value={budgetValue}
                  onChange={(event) => setBudgetValue(event.target.value)}
                />
              </Field>
            )}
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
              onClick={() =>
                void onAddPhase(
                  phaseName,
                  phasePrompt,
                  additional,
                  temporaryKey,
                  phaseImprovementId,
                )
              }
            >
              {busy ? "Queuing..." : `Add ${additional} steps`}
            </Button>
          </div>
        </Panel>
      )}

      <div className="run-actions">
        <Button
          variant="secondary"
          icon={<Scale size={17} />}
          onClick={onCompare}
        >
          Compare and branch
        </Button>
        <a
          className="button button-secondary"
          href={`/api/runs/${run.id}/telemetry.json`}
          download
        >
          <FileJson size={17} /> Export JSON
        </a>
        <a
          className="button button-secondary"
          href={`/api/runs/${run.id}/telemetry.csv`}
          download
        >
          <FileSpreadsheet size={17} /> Export CSV
        </a>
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
      <p className="cost-disclaimer">
        Cost values are estimates based on recorded usage and the app&apos;s
        pricing catalog. Your OpenAI invoice is the billing source of truth.
      </p>
    </div>
  );
}

function usd(value: string) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
    maximumFractionDigits: 3,
  }).format(Number(value));
}
function formatEstimate(estimate: CostEstimate) {
  return estimate.totalEstimateUsd
    ? usd(estimate.totalEstimateUsd)
    : `${usd(estimate.minimumEstimateUsd)}-${usd(estimate.maximumEstimateUsd)}`;
}
function costBasis(value?: string | null) {
  if (value === "providerUsage") return "Provider-reported usage";
  if (value === "catalogEstimate") return "Pricing catalog estimate";
  if (value === "mock") return "Mock";
  return "Unavailable";
}
function usageLabel(step?: Run["steps"][number]) {
  if (!step) return "Usage not returned by provider";
  const values = [
    step.usage.inputTextTokens,
    step.usage.inputImageTokens,
    step.usage.outputImageTokens,
  ];
  if (values.every((value) => value === null))
    return "Usage not returned by provider";
  return `${step.usage.totalTokens ?? values.reduce<number>((sum, value) => sum + (value ?? 0), 0)} tokens`;
}
function currentAttempt(run: Run) {
  const attempt = run.steps.at(-1)?.attempts.at(-1);
  return attempt ? `Attempt ${attempt.attemptNumber}: ${attempt.status}` : null;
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
