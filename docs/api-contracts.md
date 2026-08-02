# API contracts

All public JSON uses camelCase and UTC ISO 8601 timestamps. Frontend responses are parsed with Zod; backend responses are modeled with Pydantic.

| Method | Path                           | Purpose                                        |
| ------ | ------------------------------ | ---------------------------------------------- |
| `GET`  | `/health`                      | Process liveness                               |
| `GET`  | `/ready`                       | Database, storage, runtime, and SDK readiness  |
| `GET`  | `/api/tool-manifest`           | Tool discovery and capabilities                |
| `GET`  | `/api/config`                  | Runtime-safe model and upload configuration    |
| `POST` | `/api/runs`                    | Store a source and execute one generation step |
| `GET`  | `/api/runs`                    | List saved run details                         |
| `GET`  | `/api/runs/{id}`               | Reopen one run                                 |
| `GET`  | `/api/artifacts/{id}/content`  | Render an artifact inline                      |
| `GET`  | `/api/artifacts/{id}/download` | Download an artifact                           |

`POST /api/runs` accepts multipart fields `image`, `name`, `prompt`, and `model`. A temporary key may be sent as `X-OpenAI-API-Key`; it is never returned or persisted.

Errors use `{ "error": { "code", "message", "requestId", "details" } }`. Stable codes cover validation, unsupported images, missing keys, authentication, rate limits, timeouts, provider failures, storage, database, not found, and unknown failures. Stack traces and provider bodies are private.
