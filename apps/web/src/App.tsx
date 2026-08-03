import { useEffect, useMemo, useState } from "react";
import type { Run, RuntimeConfig } from "@image-telephone/contracts";
import { api } from "./api/client";
import { PollingRunEvents } from "./api/run-events";
import { AppShell, type View } from "./components/AppShell";
import { HistoryView } from "./features/history/HistoryView";
import { PrepareView, type Draft } from "./features/prepare/PrepareView";
import { CompareView } from "./features/compare/CompareView";
import { RunView } from "./features/run/RunView";
import type { AddPhaseOptions } from "./components/AddPhaseDialog";
import { ExportsView } from "./features/exports/ExportsView";

const defaultPrompt =
  "Recreate this image faithfully. Preserve the composition, subjects, colors, lighting, texture, typography, and spatial relationships without adding new elements.";
const initialDraft: Draft = {
  originType: "uploadedImage",
  file: null,
  name: "",
  initialPrompt: "",
  iterationPrompt: defaultPrompt,
  model: "",
  key: "",
  iterations: 5,
  size: "auto",
  sizeMode: "auto",
  width: 1024,
  height: 1024,
  quality: "auto",
  outputFormat: "png",
  outputCompression: null,
  background: "auto",
  moderation: "auto",
  budget: "",
  phases: [
    {
      id: "phase-1",
      name: "Phase 1",
      prompt: defaultPrompt,
      requestedSteps: 5,
    },
  ],
};
const activeStatuses = new Set(["queued", "running"]);

export default function App() {
  const events = useMemo(() => new PollingRunEvents(api.run), []);
  const [view, setView] = useState<View>("new");
  const [theme, setTheme] = useState<"dark" | "light">(() =>
    localStorage.getItem("image-telephone-theme") === "light"
      ? "light"
      : "dark",
  );
  const [config, setConfig] = useState<RuntimeConfig | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [run, setRun] = useState<Run | null>(null);
  const [exportRunId, setExportRunId] = useState<string | null>(null);
  const [draft, setDraft] = useState(initialDraft);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const activeRunId = run?.id;
  const activeRunStatus = run?.status;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("image-telephone-theme", theme);
  }, [theme]);

  useEffect(() => {
    void Promise.all([api.config(), api.runs()])
      .then(([nextConfig, nextRuns]) => {
        setConfig(nextConfig);
        setDraft((value) => ({
          ...value,
          model: value.model || nextConfig.defaultModel,
        }));
        setRuns(nextRuns);
        const id = sessionStorage.getItem("image-telephone-run");
        const restored = nextRuns.find((item) => item.id === id);
        if (restored) {
          setRun(restored);
          setView((current) => (current === "new" ? "workspace" : current));
        }
      })
      .catch((caught) => setError(message(caught)));
  }, []);

  useEffect(() => {
    if (
      !activeRunId ||
      !activeRunStatus ||
      !activeStatuses.has(activeRunStatus)
    )
      return;
    return events.subscribe(
      activeRunId,
      (updated) => {
        setRun(updated);
        setRuns((current) => upsert(current, updated));
      },
      (caught) => setError(message(caught)),
    );
  }, [events, activeRunId, activeRunStatus]);

  const navigate = (next: View) => {
    setView(next);
    setError(null);
    if (next === "history") {
      void api
        .runs()
        .then(setRuns)
        .catch((caught) => setError(message(caught)));
    }
  };

  const start = async () => {
    setBusy(true);
    setError(null);
    const settings = {
      model: draft.model,
      quality: draft.quality,
      sizeMode: draft.sizeMode,
      size:
        draft.sizeMode === "custom"
          ? `${draft.width}x${draft.height}`
          : draft.size,
      width: draft.sizeMode === "custom" ? draft.width : null,
      height: draft.sizeMode === "custom" ? draft.height : null,
      outputFormat: draft.outputFormat,
      outputCompression: draft.outputCompression,
      background: draft.background,
      moderation: draft.moderation,
    } as const;
    try {
      let created: Run;
      if (draft.originType === "textPrompt") {
        created = await api.createPromptRun({
          name: draft.name || "Untitled prompt run",
          initialPrompt: draft.initialPrompt,
          iterationPrompt: draft.iterationPrompt,
          iterations: draft.iterations,
          phases: draft.phases.map(
            ({ name, prompt, requestedSteps, promptImprovementId }) => ({
              name,
              prompt,
              requestedSteps,
              ...(promptImprovementId ? { promptImprovementId } : {}),
            }),
          ),
          ...(draft.initialPromptImprovementId
            ? { initialPromptImprovementId: draft.initialPromptImprovementId }
            : {}),
          settings,
          ...(draft.budget
            ? {
                estimatedBudgetMicroUsd: Math.round(
                  Number(draft.budget) * 1_000_000,
                ),
              }
            : {}),
        });
      } else {
        if (!draft.file) return;
        const form = new FormData();
        form.set("image", draft.file);
        form.set("name", draft.name || "Untitled run");
        form.set("prompt", draft.iterationPrompt);
        form.set("model", draft.model);
        form.set("iterations", String(draft.iterations));
        form.set(
          "phases",
          JSON.stringify(
            draft.phases.map(
              ({ name, prompt, requestedSteps, promptImprovementId }) => ({
                name,
                prompt,
                requestedSteps,
                ...(promptImprovementId ? { promptImprovementId } : {}),
              }),
            ),
          ),
        );
        Object.entries(settings).forEach(([key, value]) => {
          if (value !== null) form.set(key, String(value));
        });
        if (draft.budget)
          form.set(
            "estimatedBudgetMicroUsd",
            String(Math.round(Number(draft.budget) * 1_000_000)),
          );
        created = await api.createImageRun(form);
      }
      const queued = await api.startRun(created.id, draft.key);
      setRun(queued);
      setRuns((current) => upsert(current, queued));
      sessionStorage.setItem("image-telephone-run", queued.id);
      setView("workspace");
    } catch (caught) {
      setError(message(caught));
    } finally {
      setBusy(false);
    }
  };

  const addPhase = async (options: AddPhaseOptions): Promise<boolean> => {
    if (!run) return false;
    setBusy(true);
    setError(null);
    try {
      const phase = {
        name: options.name,
        prompt: options.prompt,
        requestedSteps: options.steps,
        ...(options.promptImprovementId
          ? { promptImprovementId: options.promptImprovementId }
          : {}),
      };
      if (options.startMode === "candidateSet") {
        await api.createCandidateBatch(
          run.id,
          {
            candidateCount: options.candidateCount,
            newPhase: phase,
            startImmediately: true,
            ...(options.estimatedBudgetMicroUsd !== undefined
              ? { estimatedBudgetMicroUsd: options.estimatedBudgetMicroUsd }
              : {}),
            ...(options.removeBudget ? { removeBudget: true } : {}),
          },
          options.temporaryKey,
        );
      } else {
        await api.appendPhase(
          run.id,
          {
            ...phase,
            startImmediately: true,
            ...(options.estimatedBudgetMicroUsd !== undefined
              ? { estimatedBudgetMicroUsd: options.estimatedBudgetMicroUsd }
              : {}),
            ...(options.removeBudget ? { removeBudget: true } : {}),
          },
          options.temporaryKey,
        );
      }
      const updated = await api.run(run.id);
      setRun(updated);
      setRuns((current) => upsert(current, updated));
      return true;
    } catch (caught) {
      setError(message(caught));
      return false;
    } finally {
      setBusy(false);
    }
  };

  const stopRun = async () => {
    if (!run) return;
    setBusy(true);
    setError(null);
    try {
      await api.stopRun(run.id);
      const updated = await api.run(run.id);
      setRun(updated);
      setRuns((current) => upsert(current, updated));
    } catch (caught) {
      setError(message(caught));
    } finally {
      setBusy(false);
    }
  };

  const retryStep = async (index: number, key: string) => {
    if (!run) return;
    setBusy(true);
    setError(null);
    try {
      await api.retryStep(run.id, index, key);
      const updated = await api.run(run.id);
      setRun(updated);
      setRuns((current) => upsert(current, updated));
    } catch (caught) {
      setError(message(caught));
    } finally {
      setBusy(false);
    }
  };

  const deleteRun = async (selected: Run) => {
    setBusy(true);
    setError(null);
    const deletingCurrent = run?.id === selected.id;
    setRuns((current) => current.filter((item) => item.id !== selected.id));
    if (deletingCurrent) {
      setRun(null);
      sessionStorage.removeItem("image-telephone-run");
      setView("history");
    }
    try {
      await api.deleteRun(selected.id);
    } catch (caught) {
      setRuns((current) => upsert(current, selected));
      if (deletingCurrent) {
        setRun(selected);
        sessionStorage.setItem("image-telephone-run", selected.id);
        setView("workspace");
      }
      setError(message(caught));
      throw caught;
    } finally {
      setBusy(false);
    }
  };

  const open = (selected: Run) => {
    setRun(selected);
    setError(null);
    sessionStorage.setItem("image-telephone-run", selected.id);
    setView("workspace");
  };

  const openCompare = (selected: Run = run as Run) => {
    if (selected) {
      setRun(selected);
      sessionStorage.setItem("image-telephone-run", selected.id);
    }
    setView("compare");
    setError(null);
  };

  const openExports = (selected: Run | null = run) => {
    if (selected) setExportRunId(selected.id);
    setView("exports");
    setError(null);
  };

  const startBranch = async (created: Run) => {
    setBusy(true);
    setError(null);
    try {
      const queued = await api.startRun(created.id, draft.key);
      setRun(queued);
      setRuns((current) => upsert(current, queued));
      sessionStorage.setItem("image-telephone-run", queued.id);
      setView("workspace");
    } catch (caught) {
      setRun(created);
      setRuns((current) => upsert(current, created));
      setView("workspace");
      setError(message(caught));
    } finally {
      setBusy(false);
    }
  };

  return (
    <AppShell
      view={view}
      onNavigate={navigate}
      theme={theme}
      onTheme={() => setTheme(theme === "dark" ? "light" : "dark")}
      status={view === "workspace" ? run?.status : undefined}
    >
      {view === "new" ? (
        <PrepareView
          draft={draft}
          setDraft={setDraft}
          config={config}
          running={busy}
          error={error}
          onStart={() => void start()}
        />
      ) : view === "history" ? (
        <HistoryView
          runs={runs}
          busy={busy}
          error={error}
          onOpen={open}
          onDelete={deleteRun}
          onExport={(selected) => openExports(selected)}
        />
      ) : view === "compare" ? (
        <CompareView
          run={run}
          runs={runs}
          onSelectRun={openCompare}
          onBranch={(created) => void startBranch(created)}
          onExport={() => openExports(run)}
        />
      ) : view === "exports" ? (
        <ExportsView
          runs={runs}
          initialRunId={exportRunId ?? run?.id ?? null}
          onOpenRun={open}
        />
      ) : (
        <RunView
          run={run}
          config={config}
          temporaryKey={draft.key}
          busy={busy}
          error={error}
          onTemporaryKey={(key) => setDraft((value) => ({ ...value, key }))}
          onAddPhase={addPhase}
          onStop={stopRun}
          onRetry={retryStep}
          onDelete={deleteRun}
          onNew={() => navigate("new")}
          onHistory={() => navigate("history")}
          onCompare={() => openCompare()}
          onExport={() => openExports(run)}
          onRunUpdate={(updated) => {
            setRun(updated);
            setRuns((current) => upsert(current, updated));
          }}
        />
      )}
    </AppShell>
  );
}

function upsert(runs: Run[], run: Run) {
  return [run, ...runs.filter((item) => item.id !== run.id)].sort((a, b) =>
    b.createdAt.localeCompare(a.createdAt),
  );
}

function message(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong.";
}
