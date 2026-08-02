import {
  DollarSign,
  FileImage,
  ImagePlus,
  KeyRound,
  LockKeyhole,
  Minus,
  Plus,
  Sparkles,
  Type,
  Upload,
} from "lucide-react";
import {
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
} from "react";
import type {
  CostEstimate,
  RuntimeConfig,
  RunOriginType,
} from "@image-telephone/contracts";
import { api } from "../../api/client";
import {
  Button,
  Field,
  Notice,
  Panel,
  SectionHeader,
} from "../../components/ui";

export interface Draft {
  originType: Exclude<RunOriginType, "branch">;
  file: File | null;
  name: string;
  initialPrompt: string;
  iterationPrompt: string;
  model: string;
  key: string;
  iterations: number;
  sizeMode: "auto" | "preset" | "custom";
  size: string;
  width: number;
  height: number;
  quality: string;
  outputFormat: "png" | "jpeg" | "webp";
  outputCompression: number | null;
  background: string;
  moderation: string;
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
  const capability = config?.models.find((item) => item.id === draft.model);
  const sizePresets = capability?.sizePresets.length
    ? capability.sizePresets
    : (capability?.supportedSizes.filter((size) => size !== "auto") ?? []);
  const qualities = capability?.qualities.length
    ? capability.qualities
    : (capability?.supportedQualities ?? []);
  const outputFormats = capability?.outputFormats.length
    ? capability.outputFormats
    : (capability?.supportedFormats ?? []);
  const customError = validateCustom(draft, capability?.customSize);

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
    if (!draft.model || customError) return;
    setEstimateLoading(true);
    const timeout = window.setTimeout(() => {
      void api
        .costEstimate({
          model: draft.model,
          size:
            draft.sizeMode === "custom"
              ? `${draft.width}x${draft.height}`
              : draft.size,
          quality: draft.quality,
          iterations: draft.iterations,
          originType: draft.originType,
        })
        .then(setEstimate)
        .catch(() => setEstimate(null))
        .finally(() => setEstimateLoading(false));
    }, 250);
    return () => window.clearTimeout(timeout);
  }, [
    customError,
    draft.height,
    draft.iterations,
    draft.model,
    draft.originType,
    draft.quality,
    draft.size,
    draft.sizeMode,
    draft.width,
  ]);

  const sourceReady =
    draft.originType === "textPrompt"
      ? !!draft.initialPrompt.trim()
      : !!draft.file;
  const canStart =
    sourceReady &&
    (draft.iterations === 1 || !!draft.iterationPrompt.trim()) &&
    !!draft.model &&
    !customError &&
    !running &&
    (!!config?.apiKeyConfigured || !!config?.mockGeneration || !!draft.key);

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <p>New run</p>
          <h1>Start an image telephone run</h1>
          <span>
            Choose the first frame, then let each result feed the next step.
          </span>
        </div>
      </header>
      {error && <Notice tone="error">{error}</Notice>}

      <div
        className="mode-choice"
        role="radiogroup"
        aria-label="Starting point"
      >
        <button
          type="button"
          role="radio"
          aria-checked={draft.originType === "uploadedImage"}
          className={draft.originType === "uploadedImage" ? "selected" : ""}
          onClick={() =>
            setDraft((value) => ({ ...value, originType: "uploadedImage" }))
          }
        >
          <ImagePlus size={22} />
          <span>
            <strong>Start from an image</strong>
            <small>Upload the source frame to edit.</small>
          </span>
        </button>
        <button
          type="button"
          role="radio"
          aria-checked={draft.originType === "textPrompt"}
          className={draft.originType === "textPrompt" ? "selected" : ""}
          onClick={() =>
            setDraft((value) => ({ ...value, originType: "textPrompt" }))
          }
        >
          <Type size={22} />
          <span>
            <strong>Start from a prompt</strong>
            <small>Generate the first frame from text.</small>
          </span>
        </button>
      </div>

      <div className="prepare-grid">
        <Panel className="source-panel">
          <SectionHeader
            eyebrow="Starting point"
            title={
              draft.originType === "textPrompt"
                ? "First image prompt"
                : "Input image"
            }
          />
          {draft.originType === "textPrompt" ? (
            <Field
              label="Describe the first image"
              hint={`${draft.initialPrompt.length}/4000`}
            >
              <textarea
                rows={12}
                maxLength={4000}
                value={draft.initialPrompt}
                placeholder="A detailed description of the image to create..."
                onChange={(event) =>
                  setDraft((value) => ({
                    ...value,
                    initialPrompt: event.target.value,
                  }))
                }
              />
            </Field>
          ) : (
            <>
              <button
                className={`dropzone ${preview ? "has-preview" : ""}`}
                type="button"
                onClick={() => input.current?.click()}
              >
                <input
                  ref={input}
                  aria-label="Source image upload"
                  type="file"
                  accept={config?.supportedMediaTypes.join(",")}
                  hidden
                  onChange={(event) => {
                    const file = event.target.files?.[0] ?? null;
                    setDraft((value) => ({
                      ...value,
                      file,
                      name:
                        value.name || file?.name.replace(/\.[^.]+$/, "") || "",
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
                    <span>{formatBytes(draft.file.size)}</span>
                  </div>
                  <Button
                    variant="quiet"
                    onClick={() => input.current?.click()}
                  >
                    Replace
                  </Button>
                </div>
              )}
            </>
          )}
        </Panel>

        <Panel className="settings-panel">
          <SectionHeader eyebrow="Instructions" title="Generation setup" />
          <Field label="Run name">
            <input
              maxLength={100}
              value={draft.name}
              onChange={(event) =>
                setDraft((value) => ({ ...value, name: event.target.value }))
              }
            />
          </Field>
          <Field
            label="Iteration prompt"
            hint={`${draft.iterationPrompt.length}/4000`}
          >
            <textarea
              rows={6}
              maxLength={4000}
              value={draft.iterationPrompt}
              onChange={(event) =>
                setDraft((value) => ({
                  ...value,
                  iterationPrompt: event.target.value,
                }))
              }
            />
          </Field>
          <Field label="Iterations" hint="Choose 1 to 50 sequential results.">
            <div className="stepper">
              <button
                type="button"
                aria-label="Decrease iterations"
                disabled={draft.iterations <= 1}
                onClick={() =>
                  setDraft((value) => ({
                    ...value,
                    iterations: Math.max(1, value.iterations - 1),
                  }))
                }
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
                  setDraft((value) => ({
                    ...value,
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
                disabled={draft.iterations >= 50}
                onClick={() =>
                  setDraft((value) => ({
                    ...value,
                    iterations: Math.min(50, value.iterations + 1),
                  }))
                }
              >
                <Plus size={17} />
              </button>
            </div>
          </Field>

          <details className="settings-disclosure">
            <summary>Advanced settings</summary>
            <div className="advanced-grid">
              <Field label="Image model">
                <select
                  value={draft.model}
                  onChange={(event) =>
                    setDraft((value) => ({
                      ...value,
                      model: event.target.value,
                    }))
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
              <Field label="Output size">
                <select
                  value={
                    draft.sizeMode === "preset" ? draft.size : draft.sizeMode
                  }
                  onChange={(event) =>
                    setDraft((value) => ({
                      ...value,
                      sizeMode:
                        event.target.value === "auto" ||
                        event.target.value === "custom"
                          ? event.target.value
                          : "preset",
                      size:
                        event.target.value === "auto"
                          ? "auto"
                          : event.target.value === "custom"
                            ? value.size
                            : event.target.value,
                    }))
                  }
                >
                  <option value="auto">Auto</option>
                  {sizePresets.map((size) => (
                    <option key={size} value={size}>
                      {size}
                    </option>
                  ))}
                  {capability?.sizeModes.includes("custom") && (
                    <option value="custom">Custom</option>
                  )}
                </select>
              </Field>
              {draft.sizeMode === "custom" && (
                <>
                  <Field label="Width">
                    <input
                      type="number"
                      step={16}
                      value={draft.width}
                      onChange={(event) =>
                        setDraft((value) => ({
                          ...value,
                          width: Number(event.target.value),
                        }))
                      }
                    />
                  </Field>
                  <Field label="Height">
                    <input
                      type="number"
                      step={16}
                      value={draft.height}
                      onChange={(event) =>
                        setDraft((value) => ({
                          ...value,
                          height: Number(event.target.value),
                        }))
                      }
                    />
                  </Field>
                </>
              )}
              <Field label="Quality">
                <select
                  value={draft.quality}
                  onChange={(event) =>
                    setDraft((value) => ({
                      ...value,
                      quality: event.target.value,
                    }))
                  }
                >
                  {qualities.map((quality) => (
                    <option key={quality} value={quality}>
                      {label(quality)}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Output format">
                <select
                  value={draft.outputFormat}
                  onChange={(event) =>
                    setDraft((value) => ({
                      ...value,
                      outputFormat: event.target.value as Draft["outputFormat"],
                      outputCompression:
                        event.target.value === "png"
                          ? null
                          : value.outputCompression,
                    }))
                  }
                >
                  {outputFormats.map((format) => (
                    <option key={format} value={format}>
                      {format.toUpperCase()}
                    </option>
                  ))}
                </select>
              </Field>
              {capability?.compressionFormats.includes(draft.outputFormat) && (
                <Field
                  label="Compression"
                  hint="0 keeps maximum quality; 100 is strongest."
                >
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={draft.outputCompression ?? 10}
                    onChange={(event) =>
                      setDraft((value) => ({
                        ...value,
                        outputCompression: Number(event.target.value),
                      }))
                    }
                  />
                </Field>
              )}
              <Field label="Background">
                <select
                  value={draft.background}
                  onChange={(event) =>
                    setDraft((value) => ({
                      ...value,
                      background: event.target.value,
                    }))
                  }
                >
                  {capability?.backgrounds.map((background) => (
                    <option key={background} value={background}>
                      {label(background)}
                    </option>
                  ))}
                </select>
              </Field>
              {draft.originType === "textPrompt" &&
                capability?.moderationOperations.includes("generate") && (
                  <Field label="First-frame moderation">
                    <select
                      value={draft.moderation}
                      onChange={(event) =>
                        setDraft((value) => ({
                          ...value,
                          moderation: event.target.value,
                        }))
                      }
                    >
                      <option value="auto">Standard filtering</option>
                      <option value="low">Less restrictive</option>
                    </select>
                  </Field>
                )}
              <Field
                label="Estimated spending limit"
                hint="Optional app estimate, not a provider billing limit."
              >
                <div className="money-input">
                  <DollarSign size={16} />
                  <input
                    aria-label="Estimated spending limit"
                    inputMode="decimal"
                    placeholder="No limit"
                    value={draft.budget}
                    onChange={(event) =>
                      setDraft((value) => ({
                        ...value,
                        budget: event.target.value.replace(/[^0-9.]/g, ""),
                      }))
                    }
                  />
                </div>
              </Field>
            </div>
            {customError && <Notice tone="error">{customError}</Notice>}
            {draft.sizeMode === "custom" &&
              draft.width * draft.height >
                (capability?.customSize.experimentalPixelsAbove ??
                  Infinity) && (
                <Notice tone="warning">
                  Outputs above 2560 x 1440 total pixels are currently
                  experimental.
                </Notice>
              )}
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
              <details>
                <summary>Pricing details</summary>
                <p>{estimate.warning}</p>
                <p>
                  {estimate.catalog.version} / verified{" "}
                  {estimate.catalog.verifiedAt}
                </p>
              </details>
            )}
          </section>
          {config?.mockGeneration && (
            <Notice tone="warning">
              <strong>Mock mode is active.</strong> Prompt roots are rendered
              deterministically, and later steps reuse the prior frame without
              calling OpenAI.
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
                  onChange={(event) =>
                    setDraft((value) => ({ ...value, key: event.target.value }))
                  }
                  placeholder="sk-..."
                />
              </div>
            </Field>
          )}
          {!config?.mockGeneration && (
            <Notice>
              <LockKeyhole size={17} />{" "}
              {draft.originType === "textPrompt"
                ? "Your prompts are sent to OpenAI."
                : "The source image and prompts are sent to OpenAI."}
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

function validateCustom(draft: Draft, limits?: Record<string, number>) {
  if (draft.sizeMode !== "custom" || !limits) return null;
  const pixels = draft.width * draft.height;
  if (
    draft.width % limits.dimensionMultiple ||
    draft.height % limits.dimensionMultiple
  )
    return "Width and height must be multiples of 16.";
  if (Math.max(draft.width, draft.height) > limits.maximumEdge)
    return "Neither edge can exceed 3840 px.";
  if (pixels < limits.minimumPixels || pixels > limits.maximumPixels)
    return "Image area must be between 655,360 and 8,294,400 pixels.";
  if (
    Math.max(draft.width, draft.height) / Math.min(draft.width, draft.height) >
    limits.maximumAspectRatio
  )
    return "Aspect ratio cannot exceed 3:1.";
  return null;
}
function label(value: string) {
  return value[0].toUpperCase() + value.slice(1);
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
