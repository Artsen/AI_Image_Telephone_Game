import {
  FileImage,
  KeyRound,
  LockKeyhole,
  DollarSign,
  Minus,
  Plus,
  Sparkles,
  Upload,
} from "lucide-react";
import {
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
} from "react";
import type { RuntimeConfig } from "@image-telephone/contracts";
import type { CostEstimate } from "@image-telephone/contracts";
import { api } from "../../api/client";
import {
  Button,
  Field,
  Notice,
  Panel,
  SectionHeader,
} from "../../components/ui";

export interface Draft {
  file: File | null;
  name: string;
  prompt: string;
  model: string;
  key: string;
  iterations: number;
  size: string;
  quality: string;
  outputFormat: "png";
  budget: string;
}
export function PrepareView({
  draft,
  setDraft,
  config,
  running,
  error,
  onStart,
}: {
  draft: Draft;
  setDraft: Dispatch<SetStateAction<Draft>>;
  config: RuntimeConfig | null;
  running: boolean;
  error: string | null;
  onStart: () => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [estimate, setEstimate] = useState<CostEstimate | null>(null);
  const [estimateLoading, setEstimateLoading] = useState(false);
  useEffect(() => {
    if (!draft.file) {
      setPreview(null);
      return;
    }
    const objectUrl = URL.createObjectURL(draft.file);
    setPreview(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [draft.file]);
  useEffect(() => {
    if (!draft.model) return;
    setEstimateLoading(true);
    const timeout = window.setTimeout(() => {
      void api
        .costEstimate({
          model: draft.model,
          size: draft.size,
          quality: draft.quality,
          iterations: draft.iterations,
        })
        .then(setEstimate)
        .catch(() => setEstimate(null))
        .finally(() => setEstimateLoading(false));
    }, 250);
    return () => window.clearTimeout(timeout);
  }, [draft.iterations, draft.model, draft.quality, draft.size]);
  const canStart =
    !!draft.file &&
    !!draft.prompt.trim() &&
    !!draft.model &&
    !running &&
    (!!config?.apiKeyConfigured || !!config?.mockGeneration || !!draft.key);
  return (
    <div className="page">
      <header className="page-header">
        <div>
          <p>New run</p>
          <h1>Start an image telephone run</h1>
          <span>Each generated image becomes the input for the next step.</span>
        </div>
      </header>
      {error && <Notice tone="error">{error}</Notice>}
      <div className="prepare-grid">
        <Panel className="source-panel">
          <SectionHeader eyebrow="Source 01" title="Input image" />
          <button
            className={`dropzone ${preview ? "has-preview" : ""}`}
            type="button"
            onClick={() => input.current?.click()}
          >
            <input
              ref={input}
              aria-label="Source image upload"
              type="file"
              accept="image/png,image/jpeg,image/webp"
              hidden
              onChange={(event) => {
                const file = event.target.files?.[0] ?? null;
                setDraft((current) => ({
                  ...current,
                  file,
                  name:
                    current.name || file?.name.replace(/\.[^.]+$/, "") || "",
                }));
              }}
            />
            {preview ? (
              <img src={preview} alt="Selected source preview" />
            ) : (
              <>
                <Upload size={28} />
                <strong>Choose an image</strong>
                <span>
                  PNG, JPEG, or WebP up to{" "}
                  {config
                    ? Math.round(config.maxUploadBytes / 1024 / 1024)
                    : 20}{" "}
                  MB
                </span>
              </>
            )}
          </button>
          {draft.file && (
            <div className="source-meta">
              <FileImage size={18} />
              <div>
                <strong>{draft.file.name}</strong>
                <span>
                  {formatBytes(draft.file.size)} /{" "}
                  {draft.file.type.replace("image/", "").toUpperCase()}
                </span>
              </div>
              <Button variant="quiet" onClick={() => input.current?.click()}>
                Replace
              </Button>
            </div>
          )}
        </Panel>
        <Panel className="settings-panel">
          <SectionHeader eyebrow="Instructions" title="Generation setup" />
          <Field label="Run name">
            <input
              value={draft.name}
              maxLength={100}
              onChange={(e) =>
                setDraft((current) => ({ ...current, name: e.target.value }))
              }
            />
          </Field>
          <Field
            label="Replication prompt"
            hint={`${draft.prompt.length}/2000`}
          >
            <textarea
              rows={6}
              maxLength={2000}
              value={draft.prompt}
              onChange={(e) =>
                setDraft((current) => ({ ...current, prompt: e.target.value }))
              }
            />
          </Field>
          <details className="settings-disclosure">
            <summary>Advanced settings</summary>
            <div className="advanced-grid">
              <Field label="Output size">
                <select
                  aria-label="Output size"
                  value={draft.size}
                  onChange={(event) =>
                    setDraft((current) => ({
                      ...current,
                      size: event.target.value,
                    }))
                  }
                >
                  {config?.models
                    .find((model) => model.id === draft.model)
                    ?.supportedSizes.map((size) => (
                      <option value={size} key={size}>
                        {size === "auto" ? "Auto" : size}
                      </option>
                    ))}
                </select>
              </Field>
              <Field label="Quality">
                <select
                  aria-label="Quality"
                  value={draft.quality}
                  onChange={(event) =>
                    setDraft((current) => ({
                      ...current,
                      quality: event.target.value,
                    }))
                  }
                >
                  {config?.models
                    .find((model) => model.id === draft.model)
                    ?.supportedQualities.map((quality) => (
                      <option value={quality} key={quality}>
                        {quality[0].toUpperCase() + quality.slice(1)}
                      </option>
                    ))}
                </select>
              </Field>
              <Field label="Output format">
                <select aria-label="Output format" value="png" disabled>
                  <option value="png">PNG</option>
                </select>
              </Field>
              <Field
                label="Estimated spending limit"
                hint="Optional application-side estimate, not an OpenAI billing limit."
              >
                <div className="money-input">
                  <DollarSign size={16} />
                  <input
                    aria-label="Estimated spending limit"
                    inputMode="decimal"
                    placeholder="No limit"
                    value={draft.budget}
                    onChange={(event) =>
                      setDraft((current) => ({
                        ...current,
                        budget: event.target.value.replace(/[^0-9.]/g, ""),
                      }))
                    }
                  />
                </div>
              </Field>
            </div>
          </details>
          <section className="cost-estimate" aria-live="polite">
            <div>
              <span>
                {config?.mockGeneration ? "Mock estimate" : "Estimated cost"}
              </span>
              <strong>
                {estimateLoading
                  ? "Calculating..."
                  : estimate
                    ? formatEstimate(estimate)
                    : "Unavailable"}
              </strong>
            </div>
            {estimate && (
              <>
                <span>
                  Per step:{" "}
                  {estimate.perStepEstimateUsd
                    ? usd(estimate.perStepEstimateUsd)
                    : `${usd(Number(estimate.minimumEstimateUsd) / estimate.iterations)}-${usd(Number(estimate.maximumEstimateUsd) / estimate.iterations)}`}
                </span>
                <details>
                  <summary>Pricing details</summary>
                  <p>{estimate.warning}</p>
                  <p>
                    {estimate.catalog.version} / verified{" "}
                    {estimate.catalog.verifiedAt}
                  </p>
                </details>
              </>
            )}
          </section>
          <Field label="Image model">
            <select
              value={draft.model}
              onChange={(e) =>
                setDraft((current) => ({ ...current, model: e.target.value }))
              }
            >
              {config?.models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.label}
                  {model.deprecated ? " (deprecated)" : ""}
                </option>
              ))}
            </select>
          </Field>
          <Field
            label="Iterations"
            hint="Choose 1 to 50 sequential generations."
          >
            <div className="stepper">
              <button
                type="button"
                aria-label="Decrease iterations"
                onClick={() =>
                  setDraft((current) => ({
                    ...current,
                    iterations: Math.max(1, current.iterations - 1),
                  }))
                }
                disabled={draft.iterations <= 1}
              >
                <Minus size={17} />
              </button>
              <input
                aria-label="Iterations"
                type="number"
                min={1}
                max={50}
                value={draft.iterations}
                onChange={(event) =>
                  setDraft((current) => ({
                    ...current,
                    iterations: Math.min(
                      50,
                      Math.max(1, Number(event.target.value) || 1),
                    ),
                  }))
                }
              />
              <button
                type="button"
                aria-label="Increase iterations"
                onClick={() =>
                  setDraft((current) => ({
                    ...current,
                    iterations: Math.min(50, current.iterations + 1),
                  }))
                }
                disabled={draft.iterations >= 50}
              >
                <Plus size={17} />
              </button>
            </div>
          </Field>
          {config?.models.find((model) => model.id === draft.model) && (
            <div className="capability-row">
              <span>Edit</span>
              <span>Auto size</span>
              <span>PNG output</span>
            </div>
          )}
          {config?.mockGeneration && (
            <Notice tone="warning">
              Mock mode is active. Runs copy the previous frame without calling
              OpenAI, and generation prompts are ignored.
            </Notice>
          )}
          {!config?.apiKeyConfigured && !config?.mockGeneration && (
            <Field
              label="Temporary OpenAI API key"
              hint="Held in memory for this browser tab. Never saved or returned by the API."
            >
              <div className="key-input">
                <KeyRound size={17} />
                <input
                  aria-label="Temporary OpenAI API key"
                  type="password"
                  autoComplete="off"
                  value={draft.key}
                  onChange={(e) =>
                    setDraft((current) => ({ ...current, key: e.target.value }))
                  }
                  placeholder="sk-..."
                />
              </div>
            </Field>
          )}
          {!config?.mockGeneration && (
            <Notice>
              <LockKeyhole size={17} /> Files stay in managed local storage. The
              source image is sent to OpenAI for processing.
            </Notice>
          )}
          <Button
            onClick={onStart}
            disabled={!canStart}
            icon={<Sparkles size={18} />}
            className="start-button"
          >
            {running ? "Starting run..." : `Start ${draft.iterations}-step run`}
          </Button>
        </Panel>
      </div>
    </div>
  );
}
function usd(value: string | number) {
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
function formatBytes(value: number) {
  return value < 1024 * 1024
    ? `${Math.round(value / 1024)} KB`
    : `${(value / 1024 / 1024).toFixed(1)} MB`;
}
