import {
  configSchema,
  deleteRunSchema,
  errorSchema,
  runListSchema,
  runSchema,
  type Run,
  type DeleteRunResult,
  type RuntimeConfig,
} from "@image-telephone/contracts";
import { z } from "zod";

async function parse<T>(response: Response, schema: z.ZodType<T>): Promise<T> {
  const payload: unknown = await response.json();
  if (!response.ok) {
    const error = errorSchema.safeParse(payload);
    throw new Error(
      error.success
        ? error.data.error.message
        : `Request failed with status ${response.status}`,
    );
  }
  const result = schema.safeParse(payload);
  if (!result.success)
    throw new Error("The API returned an unexpected response.");
  return result.data;
}

export const api = {
  config: async (): Promise<RuntimeConfig> =>
    parse(await fetch("/api/config"), configSchema),
  runs: async (): Promise<Run[]> =>
    parse(await fetch("/api/runs"), runListSchema),
  run: async (id: string): Promise<Run> =>
    parse(await fetch(`/api/runs/${id}`), runSchema),
  createRun: async (form: FormData): Promise<Run> =>
    parse(
      await fetch("/api/runs", {
        method: "POST",
        body: form,
      }),
      runSchema,
    ),
  startRun: async (id: string, key: string): Promise<Run> =>
    parse(
      await fetch(`/api/runs/${id}/start`, {
        method: "POST",
        headers: key ? { "X-OpenAI-API-Key": key } : undefined,
      }),
      runSchema,
    ),
  continueRun: async (
    id: string,
    additionalIterations: number,
    key: string,
  ): Promise<Run> =>
    parse(
      await fetch(`/api/runs/${id}/continue`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(key ? { "X-OpenAI-API-Key": key } : {}),
        },
        body: JSON.stringify({ additionalIterations }),
      }),
      runSchema,
    ),
  deleteRun: async (id: string): Promise<DeleteRunResult> =>
    parse(
      await fetch(`/api/runs/${id}`, { method: "DELETE" }),
      deleteRunSchema,
    ),
};
