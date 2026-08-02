# API contracts

All public JSON uses camelCase and UTC ISO 8601 timestamps. Frontend responses are parsed with strict Zod schemas; backend responses are modeled with Pydantic.

| Method   | Path                                            | Purpose                                                |
| -------- | ----------------------------------------------- | ------------------------------------------------------ |
| `GET`    | `/health`, `/ready`                             | Liveness and dependency readiness                      |
| `GET`    | `/api/tool-manifest`, `/api/config`             | Discovery and runtime-safe capabilities                |
| `POST`   | `/api/cost-estimates`                           | Estimate selected settings without creating a run      |
| `POST`   | `/api/runs`                                     | Store a source and create a draft                      |
| `POST`   | `/api/runs/{id}/start`                          | Queue a draft                                          |
| `POST`   | `/api/runs/{id}/continue`                       | Add iterations and optionally update/remove the budget |
| `POST`   | `/api/runs/{id}/stop`                           | Cancel queued work or stop after the active step       |
| `POST`   | `/api/runs/{id}/steps/{index}/retry`            | Retry one failed logical iteration                     |
| `GET`    | `/api/runs`, `/api/runs/{id}`                   | List or reopen saved runs                              |
| `GET`    | `/api/runs/{id}/steps`, `/api/runs/{id}/status` | Ordered detail and compact progress                    |
| `GET`    | `/api/runs/{id}/telemetry`                      | Run, usage, cost, step, and attempt telemetry          |
| `GET`    | `/api/runs/{id}/telemetry.json`                 | Versioned telemetry download                           |
| `GET`    | `/api/runs/{id}/telemetry.csv`                  | Escaped one-row-per-attempt download                   |
| `DELETE` | `/api/runs/{id}`                                | Delete metadata and managed files                      |
| `GET`    | `/api/artifacts/{id}/content`, `/download`      | Controlled artifact access                             |

`POST /api/runs` accepts `image`, `name`, `prompt`, `model`, `iterations` (1-50), `size`, `quality`, `outputFormat`, and optional `estimatedBudgetMicroUsd`. Start, continue, and retry accept an optional `X-OpenAI-API-Key`; it is never returned or persisted. Artifact paths, prior outputs, and attempt numbers are always resolved server-side.

Money is canonical integer micro-USD. Decimal USD fields are presentation helpers. `auto` estimates return minimum and maximum values. Usage remains null when the provider does not return it. A step cost basis is `providerUsage`, `catalogEstimate`, `mock`, or `unavailable`; every historical value retains its pricing version.

Run statuses are `draft`, `queued`, `running`, `completed`, `failed`, and `canceled`. Attempt statuses are `running`, `retrying`, `succeeded`, and `failed`. Active runs reject duplicate execution, continuation, retry, and deletion with `409`. Stop requests are idempotent.

Errors use `{ "error": { "code", "message", "requestId", "details" } }`. Stack traces, provider bodies, authorization data, storage paths, and keys remain private.
