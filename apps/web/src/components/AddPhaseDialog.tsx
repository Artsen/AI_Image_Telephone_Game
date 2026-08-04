import { KeyRound, LoaderCircle, Plus, X } from "lucide-react";
import {
  type FormEvent,
  type RefObject,
  useEffect,
  useRef,
  useState,
} from "react";
import type {
  Artifact,
  CandidateEstimate,
  CostEstimate,
  Run,
  RuntimeConfig,
} from "@image-telephone/contracts";
import { PromptImprover } from "./PromptImprover";
import { Button, Field, IconButton, Notice } from "./ui";

export type PhaseDraft = {
  name: string;
  prompt: string;
  steps: number;
  promptImprovementId?: string;
  budgetMode: "keep" | "update" | "remove";
  budgetValue: string;
  startMode: "single" | "candidateSet";
  candidateCount: number;
};

export type AddPhaseOptions = {
  name: string;
  prompt: string;
  steps: number;
  temporaryKey: string;
  promptImprovementId?: string;
  estimatedBudgetMicroUsd?: number;
  removeBudget?: boolean;
  startMode: "single" | "candidateSet";
  candidateCount: number;
};

type FieldErrors = Partial<
  Record<"name" | "prompt" | "steps" | "budget" | "key", string>
>;

export function AddPhaseDialog({
  open,
  run,
  config,
  artifact,
  sourceLabel,
  draft,
  estimate,
  candidateEstimate,
  remainingCapacity,
  temporaryKey,
  busy,
  error,
  triggerRef,
  onDraftChange,
  onTemporaryKey,
  onClose,
  onSubmit,
}: {
  open: boolean;
  run: Run;
  config: RuntimeConfig | null;
  artifact: Artifact | null;
  sourceLabel: string;
  draft: PhaseDraft;
  estimate: CostEstimate | null;
  candidateEstimate: CandidateEstimate | null;
  remainingCapacity: number;
  temporaryKey: string;
  busy: boolean;
  error: string | null;
  triggerRef: RefObject<HTMLButtonElement | null>;
  onDraftChange: (draft: PhaseDraft) => void;
  onTemporaryKey: (key: string) => void;
  onClose: () => void;
  onSubmit: (options: AddPhaseOptions) => Promise<boolean>;
}) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const nameRef = useRef<HTMLInputElement>(null);
  const [errors, setErrors] = useState<FieldErrors>({});
  const [submitting, setSubmitting] = useState(false);
  const locked = busy || submitting;
  const lockedRef = useRef(locked);
  const closeRef = useRef(onClose);
  lockedRef.current = locked;
  closeRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const trigger = triggerRef.current;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.setTimeout(() => nameRef.current?.focus(), 0);

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !lockedRef.current) {
        event.preventDefault();
        closeRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = Array.from(
        dialogRef.current?.querySelectorAll<HTMLElement>(
          'button:not([disabled]), input:not([disabled]), textarea:not([disabled]), select:not([disabled]), summary, [tabindex]:not([tabindex="-1"])',
        ) ?? [],
      );
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable.at(-1) as HTMLElement;
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      document.removeEventListener("keydown", onKeyDown);
      trigger?.focus();
    };
  }, [open, triggerRef]);

  if (!open) return null;

  const update = (changes: Partial<PhaseDraft>) =>
    onDraftChange({ ...draft, ...changes });

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (locked) return;
    const nextErrors: FieldErrors = {};
    if (!draft.name.trim()) nextErrors.name = "Enter a phase name.";
    if (!draft.prompt.trim()) nextErrors.prompt = "Enter an edit prompt.";
    if (
      !Number.isInteger(draft.steps) ||
      draft.steps < 1 ||
      draft.steps > remainingCapacity
    )
      nextErrors.steps = `Enter between 1 and ${remainingCapacity} steps.`;
    if (
      !config?.apiKeyConfigured &&
      !config?.mockGeneration &&
      !temporaryKey.trim()
    )
      nextErrors.key = "Enter an OpenAI API key for this session.";

    let estimatedBudgetMicroUsd: number | undefined;
    if (draft.budgetMode === "update") {
      const value = Number(draft.budgetValue);
      if (!Number.isFinite(value) || value < 0) {
        nextErrors.budget = "Enter a valid non-negative amount.";
      } else {
        estimatedBudgetMicroUsd = Math.round(value * 1_000_000);
        if (estimatedBudgetMicroUsd < run.estimatedCostMicroUsd)
          nextErrors.budget = `The limit cannot be below the current estimated cost of ${usd(run.estimatedCostUsd)}.`;
      }
    }
    setErrors(nextErrors);
    if (Object.keys(nextErrors).length) return;

    setSubmitting(true);
    try {
      await onSubmit({
        name: draft.name.trim(),
        prompt: draft.prompt.trim(),
        steps: draft.steps,
        temporaryKey,
        ...(draft.promptImprovementId
          ? { promptImprovementId: draft.promptImprovementId }
          : {}),
        ...(estimatedBudgetMicroUsd !== undefined
          ? { estimatedBudgetMicroUsd }
          : {}),
        ...(draft.budgetMode === "remove" ? { removeBudget: true } : {}),
        startMode: draft.startMode,
        candidateCount: draft.candidateCount,
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="dialog-backdrop add-phase-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !locked) onClose();
      }}
    >
      <div
        ref={dialogRef}
        className="dialog add-phase-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="add-phase-title"
        aria-describedby="add-phase-description"
      >
        <header className="add-phase-header">
          <div>
            <span>Continue experiment</span>
            <h2 id="add-phase-title">Add an evolution phase</h2>
            <p id="add-phase-description">
              Start from the latest available frame and apply a new relative
              edit prompt.
            </p>
          </div>
          <IconButton
            label="Close phase dialog"
            disabled={locked}
            onClick={onClose}
          >
            <X size={19} />
          </IconButton>
        </header>

        <form onSubmit={(event) => void submit(event)}>
          <div className="add-phase-dialog-body">
            <div className="add-phase-main">
              <Field label="Phase name">
                <input
                  ref={nameRef}
                  maxLength={100}
                  value={draft.name}
                  aria-invalid={Boolean(errors.name)}
                  aria-describedby={
                    errors.name ? "phase-name-error" : undefined
                  }
                  onChange={(event) => update({ name: event.target.value })}
                />
              </Field>
              {errors.name && (
                <small className="field-error" id="phase-name-error">
                  {errors.name}
                </small>
              )}

              <Field label="Relative edit prompt">
                <textarea
                  rows={7}
                  maxLength={4000}
                  value={draft.prompt}
                  aria-invalid={Boolean(errors.prompt)}
                  aria-describedby={
                    errors.prompt ? "phase-prompt-error" : undefined
                  }
                  onChange={(event) =>
                    update({
                      prompt: event.target.value,
                      promptImprovementId: undefined,
                    })
                  }
                />
              </Field>
              {errors.prompt && (
                <small className="field-error" id="phase-prompt-error">
                  {errors.prompt}
                </small>
              )}

              <details className="phase-assistant-disclosure">
                <summary>Refine prompt with AI</summary>
                <p>
                  Ask the prompt assistant for a clearer relative edit
                  instruction.
                </p>
                <PromptImprover
                  value={draft.prompt}
                  purpose="iterationEdit"
                  apiKey={temporaryKey}
                  disabled={!config?.promptAssistant.available}
                  context={{
                    runId: run.id,
                    phaseId: run.phases.at(-1)?.id,
                    artifactId: artifact?.id,
                    includeImage: Boolean(artifact),
                  }}
                  onAccept={(prompt, improvementId) =>
                    update({ prompt, promptImprovementId: improvementId })
                  }
                />
              </details>

              <Field
                label="Additional steps"
                hint={`${remainingCapacity} steps remain in this run.`}
              >
                <input
                  aria-label="Additional steps"
                  type="number"
                  min={1}
                  max={remainingCapacity}
                  value={draft.steps}
                  aria-invalid={Boolean(errors.steps)}
                  aria-describedby={
                    errors.steps ? "phase-steps-error" : undefined
                  }
                  onChange={(event) =>
                    update({ steps: Number(event.target.value) })
                  }
                />
              </Field>
              {errors.steps && (
                <small className="field-error" id="phase-steps-error">
                  {errors.steps}
                </small>
              )}

              <fieldset className="phase-mode-fieldset">
                <legend>First step result</legend>
                <div className="segmented-control">
                  <label>
                    <input
                      type="radio"
                      name="phase-start-mode"
                      checked={draft.startMode === "single"}
                      onChange={() => update({ startMode: "single" })}
                    />
                    <span>Single result</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      name="phase-start-mode"
                      checked={draft.startMode === "candidateSet"}
                      onChange={() => update({ startMode: "candidateSet" })}
                    />
                    <span>Candidate set</span>
                  </label>
                </div>
              </fieldset>
              {draft.startMode === "candidateSet" && (
                <Field
                  label="Candidate count"
                  hint="Each candidate is generated by a separate image request."
                >
                  <select
                    value={draft.candidateCount}
                    onChange={(event) =>
                      update({ candidateCount: Number(event.target.value) })
                    }
                  >
                    {[2, 3, 4].map((count) => (
                      <option value={count} key={count}>
                        {count} candidates
                      </option>
                    ))}
                  </select>
                </Field>
              )}

              <Field label="Estimated spending limit">
                <select
                  aria-label="Continuation budget action"
                  value={draft.budgetMode}
                  onChange={(event) =>
                    update({
                      budgetMode: event.target
                        .value as PhaseDraft["budgetMode"],
                    })
                  }
                >
                  <option value="keep">Keep current limit</option>
                  <option value="update">Set or increase limit</option>
                  <option value="remove">Remove limit</option>
                </select>
              </Field>
              {draft.budgetMode === "update" && (
                <>
                  <Field label="New estimated spending limit (USD)">
                    <input
                      aria-label="New estimated spending limit"
                      inputMode="decimal"
                      value={draft.budgetValue}
                      aria-invalid={Boolean(errors.budget)}
                      aria-describedby={
                        errors.budget ? "phase-budget-error" : undefined
                      }
                      onChange={(event) =>
                        update({ budgetValue: event.target.value })
                      }
                    />
                  </Field>
                  {errors.budget && (
                    <small className="field-error" id="phase-budget-error">
                      {errors.budget}
                    </small>
                  )}
                </>
              )}

              {!config?.apiKeyConfigured && !config?.mockGeneration && (
                <>
                  <Field label="Temporary OpenAI API key">
                    <div className="key-input">
                      <KeyRound size={17} />
                      <input
                        aria-label="Temporary OpenAI API key"
                        type="password"
                        autoComplete="off"
                        value={temporaryKey}
                        aria-invalid={Boolean(errors.key)}
                        aria-describedby={
                          errors.key ? "phase-key-error" : undefined
                        }
                        onChange={(event) => onTemporaryKey(event.target.value)}
                        placeholder="sk-..."
                      />
                    </div>
                  </Field>
                  {errors.key && (
                    <small className="field-error" id="phase-key-error">
                      {errors.key}
                    </small>
                  )}
                </>
              )}
            </div>

            <aside className="add-phase-summary" aria-label="Phase summary">
              <div className="phase-source-preview">
                {artifact ? (
                  <img
                    src={artifact.url}
                    alt="Frame used to start the new phase"
                  />
                ) : null}
                <div>
                  <span>Starting frame</span>
                  <strong>{sourceLabel}</strong>
                </div>
              </div>
              <dl className="phase-cost-summary">
                <div>
                  <dt>Current estimate</dt>
                  <dd>{usd(run.estimatedCostUsd)}</dd>
                </div>
                <div>
                  <dt>Additional phase</dt>
                  <dd>
                    {draft.startMode === "candidateSet"
                      ? candidateEstimate
                        ? `${usd(candidateEstimate.batchMinimumUsd)}-${usd(candidateEstimate.batchMaximumUsd)}`
                        : "Calculating..."
                      : estimate
                        ? formatEstimate(estimate)
                        : "Calculating..."}
                  </dd>
                </div>
                <div>
                  <dt>Projected total</dt>
                  <dd>
                    {draft.startMode === "candidateSet"
                      ? candidateEstimate
                        ? usd(candidateEstimate.projectedRunTotalUsd)
                        : "-"
                      : estimate
                        ? usd(estimate.newEstimatedTotalUsd)
                        : "-"}
                  </dd>
                </div>
              </dl>
              {(draft.startMode === "candidateSet"
                ? candidateEstimate?.warning
                : estimate?.warning) && (
                <Notice tone="warning">
                  {draft.startMode === "candidateSet"
                    ? candidateEstimate?.warning
                    : estimate?.warning}
                </Notice>
              )}
              {estimate && estimate.assumptions.length > 0 && (
                <details className="estimate-assumptions">
                  <summary>Estimate assumptions</summary>
                  <ul>
                    {estimate.assumptions.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                </details>
              )}
              <p className="phase-budget-note">
                {run.estimatedBudgetUsd
                  ? `Current spending limit: ${usd(run.estimatedBudgetUsd)}`
                  : "No estimated spending limit is set."}
              </p>
            </aside>
          </div>

          <footer className="add-phase-footer">
            <div aria-live="polite">
              {error ? <Notice tone="error">{error}</Notice> : null}
            </div>
            <div className="add-phase-footer-actions">
              <Button
                type="button"
                variant="quiet"
                disabled={locked}
                onClick={onClose}
              >
                Cancel
              </Button>
              <Button
                type="submit"
                disabled={locked || remainingCapacity < 1}
                icon={
                  locked ? (
                    <LoaderCircle className="spinner" size={17} />
                  ) : (
                    <Plus size={17} />
                  )
                }
              >
                {locked
                  ? "Adding phase..."
                  : draft.startMode === "candidateSet"
                    ? `Generate ${draft.candidateCount} candidates`
                    : "Add phase and start"}
              </Button>
            </div>
          </footer>
        </form>
      </div>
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
