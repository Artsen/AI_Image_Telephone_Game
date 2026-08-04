import {
  GitBranch,
  LoaderCircle,
  RotateCcw,
  Square,
  SplitSquareHorizontal,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type {
  Candidate,
  CandidateBatch,
  Run,
} from "@image-telephone/contracts";
import { api } from "../api/client";
import { Button, Notice, SectionHeader, StatusBadge } from "./ui";

const activeStatuses = new Set(["queued", "running"]);

export function CandidateDecisionPanel({
  run,
  temporaryKey,
  onRunUpdate,
}: {
  run: Run;
  temporaryKey: string;
  onRunUpdate: (run: Run) => void;
}) {
  const initial = run.candidateBatches[0] ?? null;
  const [batch, setBatch] = useState<CandidateBatch | null>(initial);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareMode, setCompareMode] = useState<
    "sideBySide" | "wipe" | "overlay" | "difference"
  >("sideBySide");
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const [branchId, setBranchId] = useState<string | null>(null);
  const [branchName, setBranchName] = useState("");
  const [branchPrompt, setBranchPrompt] = useState(run.iterationPrompt);
  const [branchSteps, setBranchSteps] = useState(5);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    const latest = run.candidateBatches[0] ?? null;
    if (latest && latest.id !== batch?.id) setBatch(latest);
  }, [batch, run.candidateBatches]);

  useEffect(() => {
    if (!batch || !activeStatuses.has(batch.status)) return;
    const timer = window.setInterval(() => {
      void api
        .candidateBatch(batch.id)
        .then((updated) => {
          setBatch(updated);
          if (!activeStatuses.has(updated.status)) {
            void api.run(run.id).then(onRunUpdate);
          }
        })
        .catch((caught) => setError(errorMessage(caught)));
    }, 350);
    return () => window.clearInterval(timer);
  }, [batch, onRunUpdate, run.id]);

  const completed = batch?.candidates.filter(
    (candidate) => candidate.status === "completed",
  );
  const compared = useMemo(
    () =>
      compareIds
        .map((id) => batch?.candidates.find((candidate) => candidate.id === id))
        .filter((item): item is Candidate => Boolean(item?.artifact)),
    [batch?.candidates, compareIds],
  );
  if (!batch) return null;

  const refreshRun = async () => onRunUpdate(await api.run(run.id));
  const act = async (operation: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await operation();
    } catch (caught) {
      setError(errorMessage(caught));
    } finally {
      setBusy(false);
    }
  };

  const toggleCompare = (id: string) =>
    setCompareIds((current) =>
      current.includes(id)
        ? current.filter((item) => item !== id)
        : [...current.slice(-1), id],
    );

  return (
    <section className="candidate-decision" aria-label="Candidate decision">
      <SectionHeader
        eyebrow={`Step ${batch.targetStepIndex} decision`}
        title={
          batch.status === "resolved"
            ? "Candidate selected"
            : "Choose the next frame"
        }
        action={<StatusBadge status={batch.status} />}
      />
      <p className="candidate-source-line">
        {batch.sourceFrameLabel} / {batch.phaseNameSnapshot} /{" "}
        {batch.candidateCount} independent requests /{" "}
        {formatUsd(batch.observedCostUsd)} observed
      </p>
      <details className="candidate-snapshot">
        <summary>Decision snapshot</summary>
        <p>{batch.promptSnapshot}</p>
        <dl>
          <div>
            <dt>Model</dt>
            <dd>{batch.model}</dd>
          </div>
          <div>
            <dt>Quality</dt>
            <dd>{batch.settings.quality}</dd>
          </div>
          <div>
            <dt>Size</dt>
            <dd>{batch.settings.size}</dd>
          </div>
          <div>
            <dt>Format</dt>
            <dd>{batch.settings.outputFormat}</dd>
          </div>
        </dl>
      </details>
      {error && <Notice tone="error">{error}</Notice>}
      {message && <Notice>{message}</Notice>}
      <div className="candidate-grid" aria-live="polite">
        {batch.candidates.map((candidate) => (
          <article className="candidate-tile" key={candidate.id}>
            <div className="candidate-image">
              {candidate.artifact ? (
                <img
                  src={candidate.artifact.url}
                  alt={`Candidate ${label(candidate.ordinal)}`}
                />
              ) : candidate.status === "running" ? (
                <LoaderCircle className="spinner" size={28} />
              ) : (
                <span>{candidate.status}</span>
              )}
            </div>
            <header>
              <strong>Candidate {label(candidate.ordinal)}</strong>
              <StatusBadge status={candidate.status} />
            </header>
            <small>
              {candidate.errorMessage ??
                `${formatDuration(candidate.latencyMs)} · ${formatCost(candidate)}`}
            </small>
            {candidate.artifact && (
              <div className="candidate-actions">
                <label>
                  <input
                    type="checkbox"
                    checked={compareIds.includes(candidate.id)}
                    onChange={() => toggleCompare(candidate.id)}
                  />
                  Compare
                </label>
                {batch.status === "awaitingSelection" && (
                  <Button
                    variant="secondary"
                    disabled={busy}
                    onClick={() => setConfirmId(candidate.id)}
                  >
                    Use this frame
                  </Button>
                )}
                <Button
                  variant="quiet"
                  icon={<GitBranch size={15} />}
                  disabled={busy || branchId !== null}
                  onClick={() => {
                    setBranchId(candidate.id);
                    setBranchName(
                      `${run.name} / Candidate ${label(candidate.ordinal)}`,
                    );
                  }}
                >
                  Promote
                </Button>
              </div>
            )}
          </article>
        ))}
      </div>

      {activeStatuses.has(batch.status) && (
        <Button
          variant="secondary"
          icon={<Square size={15} />}
          disabled={busy}
          onClick={() =>
            void act(async () => {
              setBatch(await api.cancelCandidateBatch(batch.id));
            })
          }
        >
          Stop after current candidate
        </Button>
      )}
      {["failed", "canceled", "awaitingSelection"].includes(batch.status) &&
        batch.candidates.some((candidate) =>
          ["failed", "canceled"].includes(candidate.status),
        ) && (
          <Button
            variant="secondary"
            icon={<RotateCcw size={15} />}
            disabled={busy}
            onClick={() =>
              void act(async () => {
                setBatch(await api.retryCandidateBatch(batch.id, temporaryKey));
              })
            }
          >
            Retry missing candidates
          </Button>
        )}

      {compared.length === 2 && (
        <div className="candidate-compare">
          <div className="candidate-compare-toolbar">
            <SplitSquareHorizontal size={17} />
            {(["sideBySide", "wipe", "overlay", "difference"] as const).map(
              (mode) => (
                <Button
                  key={mode}
                  variant={compareMode === mode ? "secondary" : "quiet"}
                  onClick={() => setCompareMode(mode)}
                >
                  {mode === "sideBySide"
                    ? "Side by side"
                    : mode === "wipe"
                      ? "Wipe"
                      : mode === "overlay"
                        ? "Overlay"
                        : "Difference"}
                </Button>
              ),
            )}
          </div>
          <div className={`candidate-compare-stage ${compareMode}`}>
            {compared.map((candidate) => (
              <img
                src={candidate.artifact?.url}
                alt={`Candidate ${label(candidate.ordinal)} comparison`}
                key={candidate.id}
              />
            ))}
          </div>
        </div>
      )}

      {confirmId && (
        <div className="dialog-backdrop">
          <div
            className="dialog candidate-confirm"
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="candidate-confirm-title"
            aria-describedby="candidate-confirm-description"
          >
            <h2 id="candidate-confirm-title">Commit this candidate?</h2>
            <p id="candidate-confirm-description">
              It becomes step {batch.targetStepIndex}. Other candidates remain
              in the decision history but do not enter the telephone sequence.
            </p>
            <div>
              <Button
                variant="quiet"
                disabled={busy}
                onClick={() => setConfirmId(null)}
              >
                Cancel
              </Button>
              <Button
                disabled={busy}
                onClick={() =>
                  void act(async () => {
                    const result = await api.selectCandidate(
                      batch.id,
                      confirmId,
                      temporaryKey,
                    );
                    setBatch(result.candidateBatch);
                    setConfirmId(null);
                    onRunUpdate(result.run);
                  })
                }
              >
                Commit and continue
              </Button>
            </div>
          </div>
        </div>
      )}

      {branchId && (
        <form
          className="candidate-branch-form"
          onSubmit={(event) => {
            event.preventDefault();
            void act(async () => {
              const created = await api.branchCandidate(branchId, {
                name: branchName,
                prompt: branchPrompt,
                iterations: branchSteps,
              });
              setBranchId(null);
              setMessage(`Created draft branch "${created.name}".`);
              await refreshRun();
            });
          }}
        >
          <h3>Promote candidate to a branch</h3>
          <label>
            Branch name
            <input
              required
              maxLength={100}
              value={branchName}
              onChange={(event) => setBranchName(event.target.value)}
            />
          </label>
          <label>
            Edit prompt
            <textarea
              required
              rows={3}
              maxLength={4000}
              value={branchPrompt}
              onChange={(event) => setBranchPrompt(event.target.value)}
            />
          </label>
          <label>
            Steps
            <input
              type="number"
              min={1}
              max={50}
              value={branchSteps}
              onChange={(event) => setBranchSteps(Number(event.target.value))}
            />
          </label>
          <div>
            <Button
              type="button"
              variant="quiet"
              disabled={busy}
              onClick={() => setBranchId(null)}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              disabled={busy}
              icon={<GitBranch size={15} />}
            >
              Create draft branch
            </Button>
          </div>
        </form>
      )}

      {run.candidateBatches.length > 1 && (
        <details className="candidate-history">
          <summary>Decision history ({run.candidateBatches.length})</summary>
          {run.candidateBatches.map((item) => (
            <div key={item.id}>
              <span>
                Step {item.targetStepIndex} / {item.phaseNameSnapshot}
              </span>
              <StatusBadge status={item.status} />
              <span>
                {item.selectedCandidateId ? "Selected" : "No selection"}
              </span>
            </div>
          ))}
        </details>
      )}

      {batch.status === "awaitingSelection" && completed?.length === 0 && (
        <Notice tone="error">
          No candidate completed. Retry the missing slots.
        </Notice>
      )}
    </section>
  );
}

function label(ordinal: number) {
  return String.fromCharCode(64 + ordinal);
}

function formatDuration(value: number | null) {
  return value === null ? "Waiting" : `${(value / 1000).toFixed(1)} s`;
}

function formatCost(candidate: Candidate) {
  return candidate.estimatedCostUsd
    ? new Intl.NumberFormat("en-US", {
        style: "currency",
        currency: "USD",
        maximumFractionDigits: 3,
      }).format(Number(candidate.estimatedCostUsd))
    : "Cost pending";
}

function formatUsd(value: string) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 3,
  }).format(Number(value));
}

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "The request failed.";
}
