# Architecture

## System context

```mermaid
flowchart LR
  User[Local user] --> Web[React workspace]
  Web -->|Validated JSON and multipart| API[FastAPI public boundary]
  API --> Services[Application services]
  Services --> Provider[OpenAI image edit API]
  Services --> Storage[Managed data storage]
  Services --> Repo[SQLite repositories]
  Hub[Future Artsen tool hub] -. manifest, health, runs .-> API
```

The browser owns interaction state and renders only public contracts. FastAPI owns validation and error normalization. Services orchestrate work without knowing HTTP details. Repositories map domain concepts to SQLite, while `StorageService` is the only component allowed to resolve artifact paths.

## Generation sequence

```mermaid
sequenceDiagram
  participant W as Web
  participant A as API
  participant S as Generation service
  participant D as SQLite
  participant F as Managed storage
  participant O as OpenAI adapter
  W->>A: POST /api/runs (image, fields, iterations)
  A->>S: Create draft run
  S->>F: Validate and store source
  S->>D: Insert draft and source artifact
  W->>A: POST /api/runs/{id}/start (optional key)
  A-->>W: 202 queued
  A->>S: Submit background job
  loop Until requested count or failure
    S->>O: Edit latest successful artifact
    O-->>S: Image bytes and retry count
    S->>F: Store generated artifact
    S->>D: Complete step and update run counters
    W->>A: Poll run through RunEvents interface
    A-->>W: Current artifacts and progress
  end
```

Permanent provider failures mark the step and run failed. They never create a generated artifact or substitute the input.

## Data relationships

```mermaid
erDiagram
  RUN ||--o{ STEP : contains
  RUN ||--o{ ARTIFACT : owns
  STEP ||--o| ARTIFACT : produces
  STEP }o--|| ARTIFACT : consumes
```

A run owns an ordered sequence. Step 1 consumes the source; every later step consumes the previous successful output. Continuation appends to the same run and resolves its input on the backend. Artifacts store display metadata and an internal relative storage path; public responses expose IDs and API URLs only.

## Recovery

Workers are process-local and runs continue independently of browser navigation or refresh. On API startup, queued or running runs have no reliable surviving worker, so they and any active steps are marked `failed` with the safe `interrupted` code. Completed steps and artifacts remain intact and the run can continue from the latest success.

## Boundaries

- **Frontend:** route-like view state, upload preview, theme, API response validation, and result presentation.
- **Backend:** request validation, secrets, model capabilities, retries, orchestration, persistence, and safe errors.
- **Storage:** `data/sources`, `data/generated`, and `data/temporary`; all paths are root-confined.
- **Public API:** camelCase UTC contracts. Database rows and absolute paths never cross this boundary.
- **Tool hub:** `/api/tool-manifest`, `/health`, `/ready`, and future run polling provide discovery without direct SQLite access.
