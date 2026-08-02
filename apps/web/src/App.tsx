import { useEffect, useState } from "react";
import type { Run, RuntimeConfig } from "@image-telephone/contracts";
import { api } from "./api/client";
import { AppShell, type View } from "./components/AppShell";
import { HistoryView } from "./features/history/HistoryView";
import { PrepareView, type Draft } from "./features/prepare/PrepareView";
import { RunView } from "./features/run/RunView";

const defaultPrompt =
  "Recreate this image faithfully. Preserve the composition, subjects, colors, lighting, texture, typography, and spatial relationships without adding new elements.";
const initialDraft: Draft = {
  file: null,
  name: "",
  prompt: defaultPrompt,
  model: "",
  key: "",
};

export default function App() {
  const [view, setView] = useState<View>("new"),
    [theme, setTheme] = useState<"dark" | "light">(() =>
      localStorage.getItem("image-telephone-theme") === "light"
        ? "light"
        : "dark",
    );
  const [config, setConfig] = useState<RuntimeConfig | null>(null),
    [runs, setRuns] = useState<Run[]>([]),
    [run, setRun] = useState<Run | null>(null),
    [draft, setDraft] = useState(initialDraft),
    [running, setRunning] = useState(false),
    [error, setError] = useState<string | null>(null);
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
          setView("workspace");
        }
      })
      .catch((caught) => setError(message(caught)));
  }, []);
  const navigate = (next: View) => {
    setView(next);
    if (next === "new") {
      setError(null);
    }
  };
  const start = async () => {
    if (!draft.file) return;
    setRunning(true);
    setError(null);
    setView("workspace");
    const form = new FormData();
    form.set("image", draft.file);
    form.set("name", draft.name || "Untitled run");
    form.set("prompt", draft.prompt);
    form.set("model", draft.model);
    try {
      const created = await api.createRun(form, draft.key);
      setRun(created);
      sessionStorage.setItem("image-telephone-run", created.id);
      setRuns(await api.runs());
    } catch (caught) {
      setError(message(caught));
      setView("new");
    } finally {
      setRunning(false);
    }
  };
  const open = (selected: Run) => {
    setRun(selected);
    sessionStorage.setItem("image-telephone-run", selected.id);
    setView("workspace");
  };
  return (
    <AppShell
      view={view}
      onNavigate={navigate}
      theme={theme}
      onTheme={() => setTheme(theme === "dark" ? "light" : "dark")}
      status={
        view === "workspace" ? (running ? "running" : run?.status) : undefined
      }
    >
      {view === "new" ? (
        <PrepareView
          draft={draft}
          setDraft={setDraft}
          config={config}
          running={running}
          error={error}
          onStart={() => void start()}
        />
      ) : view === "history" ? (
        <HistoryView runs={runs} onOpen={open} />
      ) : (
        <RunView run={run} running={running} onNew={() => navigate("new")} />
      )}
    </AppShell>
  );
}
function message(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong.";
}
