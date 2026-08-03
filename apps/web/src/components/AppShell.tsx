import { Download, GitCompare, History, Images, Plus } from "lucide-react";
import type { ReactNode } from "react";
import { AppMark, Button, StatusBadge, ThemeControl } from "./ui";

export type View = "new" | "workspace" | "compare" | "exports" | "history";
const items = [
  { id: "new" as const, label: "New Run", icon: Plus },
  { id: "workspace" as const, label: "Workspace", icon: Images },
  { id: "compare" as const, label: "Compare", icon: GitCompare },
  { id: "exports" as const, label: "Exports", icon: Download },
  { id: "history" as const, label: "History", icon: History },
];

export function AppShell({
  view,
  onNavigate,
  theme,
  onTheme,
  status,
  children,
}: {
  view: View;
  onNavigate: (view: View) => void;
  theme: "dark" | "light";
  onTheme: () => void;
  status?: string;
  children: ReactNode;
}) {
  const navigation = (mobile = false) => (
    <nav
      className={mobile ? "mobile-nav" : "side-nav"}
      aria-label={mobile ? "Mobile primary" : "Primary"}
    >
      {items.map(({ id, label, icon: Icon }) => (
        <button
          type="button"
          key={id}
          aria-current={view === id ? "page" : undefined}
          onClick={() => onNavigate(id)}
        >
          <Icon size={18} />
          <span>{label}</span>
        </button>
      ))}
    </nav>
  );
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <AppMark />
          <div>
            <strong>Image Telephone</strong>
            <span>Replication workspace</span>
          </div>
        </div>
        <Button icon={<Plus size={17} />} onClick={() => onNavigate("new")}>
          New run
        </Button>
        {navigation()}
        <div className="sidebar-footer">
          <span>Local workspace</span>
          <ThemeControl theme={theme} onChange={onTheme} />
        </div>
      </aside>
      <div className="shell-main">
        <header className="mobile-top">
          <div className="brand">
            <AppMark />
            <strong>Image Telephone</strong>
          </div>
          <ThemeControl theme={theme} onChange={onTheme} />
        </header>
        <main>
          {status && (
            <div className="run-strip">
              <span>Current run</span>
              <StatusBadge status={status} />
            </div>
          )}
          {children}
        </main>
        {navigation(true)}
      </div>
    </div>
  );
}
