import { Trash2, X } from "lucide-react";
import type { Run } from "@image-telephone/contracts";
import { Button, IconButton } from "./ui";

export function DeleteRunDialog({
  run,
  busy,
  onCancel,
  onConfirm,
}: {
  run: Run | null;
  busy: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  if (!run) return null;
  const fileCount = run.artifacts.length;
  return (
    <div className="dialog-backdrop" role="presentation" onMouseDown={onCancel}>
      <section
        className="dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="delete-run-title"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <header>
          <div>
            <span>Permanent action</span>
            <h2 id="delete-run-title">Delete {run.name}?</h2>
          </div>
          <IconButton label="Close delete confirmation" onClick={onCancel}>
            <X size={18} />
          </IconButton>
        </header>
        <p>
          This removes {run.steps.length} step record
          {run.steps.length === 1 ? "" : "s"} and {fileCount} managed file
          {fileCount === 1 ? "" : "s"}. This cannot be undone.
        </p>
        <footer>
          <Button variant="quiet" onClick={onCancel} disabled={busy}>
            Cancel
          </Button>
          <Button
            className="button-danger"
            icon={<Trash2 size={17} />}
            onClick={onConfirm}
            disabled={busy}
          >
            {busy ? "Deleting..." : "Delete run"}
          </Button>
        </footer>
      </section>
    </div>
  );
}
