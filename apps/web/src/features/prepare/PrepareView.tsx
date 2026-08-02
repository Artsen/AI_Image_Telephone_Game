import {
  FileImage,
  KeyRound,
  LockKeyhole,
  Sparkles,
  Upload,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { RuntimeConfig } from "@image-telephone/contracts";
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
  setDraft: (draft: Draft) => void;
  config: RuntimeConfig | null;
  running: boolean;
  error: string | null;
  onStart: () => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [preview, setPreview] = useState<string | null>(null);
  useEffect(() => {
    if (!draft.file) {
      setPreview(null);
      return;
    }
    const objectUrl = URL.createObjectURL(draft.file);
    setPreview(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [draft.file]);
  const canStart =
    !!draft.file &&
    !!draft.prompt.trim() &&
    !!draft.model &&
    !running &&
    (!!config?.apiKeyConfigured || !!draft.key);
  return (
    <div className="page">
      <header className="page-header">
        <div>
          <p>New run</p>
          <h1>Prepare one image edit</h1>
          <span>
            Set the source and replication intent for a single measured
            generation.
          </span>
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
                setDraft({
                  ...draft,
                  file,
                  name: draft.name || file?.name.replace(/\.[^.]+$/, "") || "",
                });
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
                  {formatBytes(draft.file.size)} ·{" "}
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
              onChange={(e) => setDraft({ ...draft, name: e.target.value })}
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
              onChange={(e) => setDraft({ ...draft, prompt: e.target.value })}
            />
          </Field>
          <Field label="Image model">
            <select
              value={draft.model}
              onChange={(e) => setDraft({ ...draft, model: e.target.value })}
            >
              {config?.models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.label}
                  {model.deprecated ? " (deprecated)" : ""}
                </option>
              ))}
            </select>
          </Field>
          {config?.models.find((model) => model.id === draft.model) && (
            <div className="capability-row">
              <span>Edit</span>
              <span>Auto size</span>
              <span>PNG output</span>
            </div>
          )}
          {!config?.apiKeyConfigured && (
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
                  onChange={(e) => setDraft({ ...draft, key: e.target.value })}
                  placeholder="sk-..."
                />
              </div>
            </Field>
          )}
          <Notice>
            <LockKeyhole size={17} /> Files stay in managed local storage. The
            source image is sent to OpenAI for processing.
          </Notice>
          <Button
            onClick={onStart}
            disabled={!canStart}
            icon={<Sparkles size={18} />}
            className="start-button"
          >
            {running ? "Generating image..." : "Start generation"}
          </Button>
        </Panel>
      </div>
    </div>
  );
}
function formatBytes(value: number) {
  return value < 1024 * 1024
    ? `${Math.round(value / 1024)} KB`
    : `${(value / 1024 / 1024).toFixed(1)} MB`;
}
