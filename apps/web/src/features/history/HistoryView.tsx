import { Clock3, History as HistoryIcon } from "lucide-react";
import type { Run } from "@image-telephone/contracts";
import {
  EmptyState,
  Panel,
  SectionHeader,
  StatusBadge,
} from "../../components/ui";

export function HistoryView({
  runs,
  onOpen,
}: {
  runs: Run[];
  onOpen: (run: Run) => void;
}) {
  return (
    <div className="page">
      <header className="page-header">
        <div>
          <p>Local archive</p>
          <h1>Run history</h1>
          <span>
            Saved runs remain available across browser and application restarts.
          </span>
        </div>
      </header>
      <Panel>
        <SectionHeader eyebrow={`${runs.length} saved`} title="Recent runs" />
        {runs.length === 0 ? (
          <EmptyState
            icon={<HistoryIcon />}
            title="No saved runs"
            body="Completed and failed runs will appear here."
          />
        ) : (
          <div className="history-list">
            {runs.map((run) => (
              <button key={run.id} onClick={() => onOpen(run)}>
                <div className="history-thumb">
                  {run.sourceArtifact && (
                    <img src={run.sourceArtifact.url} alt="" />
                  )}
                </div>
                <div>
                  <strong>{run.name}</strong>
                  <span>
                    <Clock3 size={14} />
                    {new Date(run.createdAt).toLocaleString()}
                  </span>
                </div>
                <span className="history-model">{run.model}</span>
                <StatusBadge status={run.status} />
              </button>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}
