import {
  Clock3,
  ExternalLink,
  History as HistoryIcon,
  Download,
  Trash2,
} from "lucide-react";
import { useState } from "react";
import type { Run } from "@image-telephone/contracts";
import { DeleteRunDialog } from "../../components/DeleteRunDialog";
import {
  EmptyState,
  IconButton,
  Notice,
  Panel,
  SectionHeader,
  StatusBadge,
} from "../../components/ui";

export function HistoryView({
  runs,
  busy,
  error,
  onOpen,
  onDelete,
  onExport,
}: {
  runs: Run[];
  busy: boolean;
  error: string | null;
  onOpen: (run: Run) => void;
  onDelete: (run: Run) => Promise<void>;
  onExport: (run: Run) => void;
}) {
  const [deleteTarget, setDeleteTarget] = useState<Run | null>(null);
  const [grouped, setGrouped] = useState(false);
  const displayRuns = grouped
    ? [...runs].sort((left, right) =>
        left.lineageId === right.lineageId
          ? left.createdAt.localeCompare(right.createdAt)
          : left.lineageId.localeCompare(right.lineageId),
      )
    : runs;
  const confirmDelete = async () => {
    if (!deleteTarget) return;
    try {
      await onDelete(deleteTarget);
      setDeleteTarget(null);
    } catch {
      // The parent displays the normalized error and leaves confirmation open.
    }
  };
  return (
    <div className="page">
      <header className="page-header">
        <div>
          <p>Local archive</p>
          <h1>Run history</h1>
          <span>Open, continue, or remove any saved telephone sequence.</span>
        </div>
      </header>
      {error && <Notice tone="error">{error}</Notice>}
      <Panel>
        <SectionHeader
          eyebrow={`${runs.length} saved`}
          title="Recent runs"
          action={
            <label className="history-group-toggle">
              <input
                type="checkbox"
                checked={grouped}
                onChange={(event) => setGrouped(event.target.checked)}
              />
              Group by lineage
            </label>
          }
        />
        {runs.length === 0 ? (
          <EmptyState
            icon={<HistoryIcon />}
            title="No saved runs"
            body="Started runs will appear here."
          />
        ) : (
          <div className="history-list">
            {displayRuns.map((run, index) => {
              const thumbnail =
                [...run.artifacts]
                  .reverse()
                  .find((item) => item.kind === "generated") ??
                run.sourceArtifact;
              const active =
                run.status === "queued" || run.status === "running";
              const startsLineage =
                grouped &&
                (index === 0 ||
                  displayRuns[index - 1].lineageId !== run.lineageId);
              return (
                <div className="history-row" key={run.id}>
                  {startsLineage && (
                    <h3 className="lineage-heading">
                      Lineage {run.lineageId.slice(-8)}
                    </h3>
                  )}
                  <article>
                    <button
                      className="history-open"
                      onClick={() => onOpen(run)}
                    >
                      <div className="history-thumb">
                        {thumbnail && <img src={thumbnail.url} alt="" />}
                      </div>
                      <div className="history-details">
                        <strong>{run.name}</strong>
                        <small className="origin-badge">
                          {originLabel(run.originType)}
                        </small>
                        <span>
                          <Clock3 size={14} />
                          {new Date(run.createdAt).toLocaleString()}
                        </span>
                      </div>
                      <span
                        className="history-prompt"
                        title={run.initialPrompt ?? run.iterationPrompt}
                      >
                        {run.initialPrompt ?? run.iterationPrompt}
                      </span>
                      <span className="history-progress">
                        {run.completedIterations} / {run.requestedIterations}{" "}
                        steps · {run.phases.length} phases
                        {run.phases.find((phase) =>
                          ["active", "paused", "failed"].includes(phase.status),
                        )
                          ? ` · ${run.phases.find((phase) => ["active", "paused", "failed"].includes(phase.status))?.name}`
                          : ""}
                      </span>
                      <span className="history-model">{run.model}</span>
                      <span className="history-cost">
                        Estimated cost {usd(run.estimatedCostUsd)}
                        {run.estimatedBudgetUsd
                          ? ` / ${usd(run.estimatedBudgetUsd)} limit`
                          : ""}
                      </span>
                      <span className="history-duration">
                        {formatDuration(run.totalLatencyMs)} /{" "}
                        {run.steps.reduce(
                          (total, step) => total + step.retryCount,
                          0,
                        )}{" "}
                        retries
                      </span>
                      <StatusBadge status={run.status} />
                      <ExternalLink size={17} aria-hidden="true" />
                    </button>
                    <div className="history-row-actions">
                      <IconButton
                        label={`Export ${run.name}`}
                        disabled={run.completedIterations === 0}
                        onClick={() => onExport(run)}
                      >
                        <Download size={17} />
                      </IconButton>
                      <IconButton
                        label={`Delete ${run.name}`}
                        disabled={active || busy}
                        onClick={() => setDeleteTarget(run)}
                      >
                        <Trash2 size={17} />
                      </IconButton>
                    </div>
                  </article>
                </div>
              );
            })}
          </div>
        )}
      </Panel>
      <DeleteRunDialog
        run={deleteTarget}
        descendantCount={
          deleteTarget ? countDescendants(runs, deleteTarget.id) : 0
        }
        busy={busy}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={() => void confirmDelete()}
      />
    </div>
  );
}

function countDescendants(runs: Run[], parentId: string) {
  const descendants = new Set<string>();
  let changed = true;
  while (changed) {
    changed = false;
    for (const run of runs) {
      if (
        run.parentRunId &&
        (run.parentRunId === parentId || descendants.has(run.parentRunId)) &&
        !descendants.has(run.id)
      ) {
        descendants.add(run.id);
        changed = true;
      }
    }
  }
  return descendants.size;
}

function usd(value: string) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
    maximumFractionDigits: 3,
  }).format(Number(value));
}

function formatDuration(value: number | null) {
  if (value === null) return "-";
  return value < 1000 ? `${value} ms` : `${(value / 1000).toFixed(1)} s`;
}

function originLabel(origin: Run["originType"]) {
  return origin === "textPrompt"
    ? "Prompt"
    : origin === "branch"
      ? "Branch"
      : "Upload";
}
