# API contracts

All public JSON uses camelCase and UTC ISO 8601 timestamps. Frontend responses are parsed with Zod; backend responses are modeled with Pydantic.

| Method   | Path                           | Purpose                                       |
| -------- | ------------------------------ | --------------------------------------------- |
| `GET`    | `/health`                      | Process liveness                              |
| `GET`    | `/ready`                       | Database, storage, runtime, and SDK readiness |
| `GET`    | `/api/tool-manifest`           | Tool discovery and capabilities               |
| `GET`    | `/api/config`                  | Runtime-safe model and upload configuration   |
| `POST`   | `/api/runs`                    | Store a source and create a draft run         |
| `POST`   | `/api/runs/{id}/start`         | Queue a draft for background execution        |
| `POST`   | `/api/runs/{id}/continue`      | Append iterations and queue a terminal run    |
| `GET`    | `/api/runs`                    | List saved run details                        |
| `GET`    | `/api/runs/{id}`               | Reopen one run                                |
| `GET`    | `/api/runs/{id}/steps`         | Read ordered step details                     |
| `GET`    | `/api/runs/{id}/status`        | Read compact progress and elapsed time        |
| `DELETE` | `/api/runs/{id}`               | Delete metadata and managed files             |
| `GET`    | `/api/artifacts/{id}/content`  | Render an artifact inline                     |
| `GET`    | `/api/artifacts/{id}/download` | Download an artifact                          |

`POST /api/runs` accepts multipart fields `image`, `name`, `prompt`, `model`, and `iterations` (1-50). Start and continue accept an optional `X-OpenAI-API-Key`; it is never returned or persisted. Continue accepts only `{ "additionalIterations": number }` and resolves the latest successful input and next index server-side.

`GET /api/config` exposes `mockGeneration` so clients can distinguish deterministic local copies from real OpenAI requests. Mock mode never requires or accepts a browser key through the workspace.

Run statuses are `draft`, `queued`, `running`, `completed`, `failed`, and `canceled`. Step statuses are `queued`, `running`, `completed`, `failed`, and `canceled`. Active runs reject duplicate starts, continuation, and deletion with `409`.

Errors use `{ "error": { "code", "message", "requestId", "details" } }`. Stable codes cover validation, unsupported images, missing keys, authentication, rate limits, timeouts, provider failures, storage, database, not found, and unknown failures. Stack traces and provider bodies are private.
