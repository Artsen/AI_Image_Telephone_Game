import {
  Clock3,
  ExternalLink,
  History as HistoryIcon,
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
}: {
  runs: Run[];
  busy: boolean;
  error: string | null;
  onOpen: (run: Run) => void;
  onDelete: (run: Run) => Promise<void>;
}) {
  const [deleteTarget, setDeleteTarget] = useState<Run | null>(null);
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
        <SectionHeader eyebrow={`${runs.length} saved`} title="Recent runs" />
        {runs.length === 0 ? (
          <EmptyState
            icon={<HistoryIcon />}
            title="No saved runs"
            body="Started runs will appear here."
          />
        ) : (
          <div className="history-list">
            {runs.map((run) => {
              const thumbnail =
                [...run.artifacts]
                  .reverse()
                  .find((item) => item.kind === "generated") ??
                run.sourceArtifact;
              const active =
                run.status === "queued" || run.status === "running";
              return (
                <article key={run.id}>
                  <button className="history-open" onClick={() => onOpen(run)}>
                    <div className="history-thumb">
                      {thumbnail && <img src={thumbnail.url} alt="" />}
                    </div>
                    <div className="history-details">
                      <strong>{run.name}</strong>
                      <span>
                        <Clock3 size={14} />
                        {new Date(run.createdAt).toLocaleString()}
                      </span>
                    </div>
                    <span className="history-progress">
                      {run.completedIterations} / {run.requestedIterations}{" "}
                      steps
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
                  <IconButton
                    label={`Delete ${run.name}`}
                    disabled={active || busy}
                    onClick={() => setDeleteTarget(run)}
                  >
                    <Trash2 size={17} />
                  </IconButton>
                </article>
              );
            })}
          </div>
        )}
      </Panel>
      <DeleteRunDialog
        run={deleteTarget}
        busy={busy}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={() => void confirmDelete()}
      />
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

function formatDuration(value: number | null) {
  if (value === null) return "-";
  return value < 1000 ? `${value} ms` : `${(value / 1000).toFixed(1)} s`;
}
