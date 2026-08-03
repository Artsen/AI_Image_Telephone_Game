import { Check, LoaderCircle, Sparkles, X } from "lucide-react";
import { useState } from "react";
import type {
  PromptImprovement,
  PromptImprovementStyle,
  PromptPurpose,
} from "@image-telephone/contracts";
import { api } from "../api/client";
import { Button, Notice } from "./ui";

export function PromptImprover({
  value,
  purpose,
  apiKey,
  disabled = false,
  context,
  onAccept,
}: {
  value: string;
  purpose: PromptPurpose;
  apiKey: string;
  disabled?: boolean;
  context?: {
    runId: string;
    phaseId?: string;
    artifactId?: string;
    includeImage?: boolean;
  };
  onAccept: (prompt: string, improvementId: string) => void;
}) {
  const [style, setStyle] = useState<PromptImprovementStyle>("faithful");
  const [suggestion, setSuggestion] = useState<PromptImprovement | null>(null);
  const [edited, setEdited] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const improve = async () => {
    setBusy(true);
    setError(null);
    try {
      const item = await api.improvePrompt(
        {
          purpose,
          style,
          originalPrompt: value,
          ...(context
            ? {
                runId: context.runId,
                phaseId: context.phaseId,
                contextArtifactId: context.artifactId,
                includeImageContext: context.includeImage,
              }
            : {}),
        },
        apiKey,
      );
      setSuggestion(item);
      setEdited(item.improvedPrompt ?? "");
      if (item.status !== "succeeded")
        setError(
          item.refusalMessage ||
            item.errorMessage ||
            "No prompt suggestion was returned.",
        );
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Prompt assistance failed.",
      );
    } finally {
      setBusy(false);
    }
  };

  const accept = async () => {
    if (!suggestion || !edited.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await api.acceptPrompt(suggestion.id, edited.trim());
      onAccept(edited.trim(), suggestion.id);
      setSuggestion(null);
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Suggestion could not be used.",
      );
    } finally {
      setBusy(false);
    }
  };

  const reject = async () => {
    if (!suggestion) return;
    setBusy(true);
    try {
      await api.rejectPrompt(suggestion.id);
      setSuggestion(null);
      setError(null);
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Suggestion could not be rejected.",
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="prompt-improver">
      <div className="prompt-improver-actions">
        <select
          aria-label="Prompt improvement style"
          value={style}
          onChange={(event) =>
            setStyle(event.target.value as PromptImprovementStyle)
          }
        >
          <option value="faithful">Faithful</option>
          <option value="creative">Creative</option>
          <option value="concise">Concise</option>
          <option value="controlled">Controlled</option>
        </select>
        <Button
          variant="secondary"
          icon={
            busy ? (
              <LoaderCircle className="spinner" size={16} />
            ) : (
              <Sparkles size={16} />
            )
          }
          disabled={disabled || busy || !value.trim()}
          onClick={() => void improve()}
        >
          Improve with AI
        </Button>
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      {suggestion?.result && (
        <div className="prompt-suggestion" aria-live="polite">
          <strong>Suggested prompt</strong>
          <p>{suggestion.result.summary}</p>
          <textarea
            aria-label="Suggested prompt"
            rows={6}
            maxLength={4000}
            value={edited}
            onChange={(event) => setEdited(event.target.value)}
          />
          {suggestion.result.warnings.length > 0 && (
            <Notice tone="warning">
              {suggestion.result.warnings.join(" ")}
            </Notice>
          )}
          <div className="prompt-suggestion-actions">
            <Button
              icon={<Check size={16} />}
              disabled={busy}
              onClick={() => void accept()}
            >
              Use suggestion
            </Button>
            <Button
              variant="quiet"
              icon={<X size={16} />}
              disabled={busy}
              onClick={() => void reject()}
            >
              Reject
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
