import type { Run } from "@image-telephone/contracts";

const terminalStatuses = new Set(["completed", "failed", "canceled"]);

export interface RunEvents {
  subscribe(
    runId: string,
    onUpdate: (run: Run) => void,
    onError: (error: unknown) => void,
  ): () => void;
}

export class PollingRunEvents implements RunEvents {
  constructor(
    private readonly load: (runId: string) => Promise<Run>,
    private readonly intervalMs = 350,
  ) {}

  subscribe(
    runId: string,
    onUpdate: (run: Run) => void,
    onError: (error: unknown) => void,
  ): () => void {
    let stopped = false;
    let inFlight = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const poll = async () => {
      if (stopped || inFlight) return;
      inFlight = true;
      try {
        const run = await this.load(runId);
        if (stopped) return;
        onUpdate(run);
        if (terminalStatuses.has(run.status)) {
          stopped = true;
          return;
        }
      } catch (error) {
        if (!stopped) onError(error);
      } finally {
        inFlight = false;
        if (!stopped) timer = setTimeout(poll, this.intervalMs);
      }
    };
    void poll();
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
    };
  }
}
