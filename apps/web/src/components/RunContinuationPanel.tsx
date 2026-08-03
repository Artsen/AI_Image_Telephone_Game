import { Plus } from "lucide-react";
import type { RefObject } from "react";
import type { Artifact, Run, RunPhase } from "@image-telephone/contracts";
import { Button, Panel, StatusBadge } from "./ui";

export function RunContinuationPanel({
  run,
  artifact,
  sourceLabel,
  phase,
  remainingCapacity,
  busy,
  triggerRef,
  onOpen,
}: {
  run: Run;
  artifact: Artifact | null;
  sourceLabel: string;
  phase: RunPhase | null;
  remainingCapacity: number;
  busy: boolean;
  triggerRef: RefObject<HTMLButtonElement | null>;
  onOpen: () => void;
}) {
  const unfinished = phase && phase.completedSteps < phase.requestedSteps;
  const title =
    run.status === "failed"
      ? "Plan work after retry"
      : run.status === "canceled" && unfinished
        ? "Unfinished phase remains"
        : "Continue experiment";
  const description =
    run.status === "failed"
      ? "Retry the failed step first. A new phase can be queued for the work that follows."
      : run.status === "canceled" && unfinished
        ? "The unfinished phase will resume before the new phase begins."
        : run.phases.length
          ? "Build another phase from the latest successful frame."
          : "Create the first evolution phase from the latest available frame.";
  const action = run.phases.length
    ? "Add another phase"
    : "Add first evolution phase";

  return (
    <Panel className="continue-summary-panel">
      <div className="continue-source-preview">
        {artifact ? <img src={artifact.url} alt="" /> : null}
        <div>
          <span>Starting frame</span>
          <strong>{sourceLabel}</strong>
        </div>
      </div>
      <div className="continue-summary-copy">
        <span className="continue-eyebrow">Continue run</span>
        <h2>{title}</h2>
        <p>{description}</p>
        {phase ? (
          <div className="continue-phase-status">
            <strong>{phase.name}</strong>
            <StatusBadge status={phase.status} />
            <span>
              {phase.completedSteps} of {phase.requestedSteps} steps
            </span>
          </div>
        ) : null}
      </div>
      <div className="continue-summary-action">
        <strong>{remainingCapacity}</strong>
        <span>steps available</span>
        <Button
          ref={triggerRef}
          icon={<Plus size={17} />}
          disabled={busy || remainingCapacity < 1}
          onClick={onOpen}
        >
          {action}
        </Button>
        {remainingCapacity < 1 ? (
          <small>This run has reached the 50-step limit.</small>
        ) : null}
      </div>
    </Panel>
  );
}
