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
  W->>A: POST /api/runs (image, fields, optional key)
  A->>S: Create one-step run
  S->>F: Validate and store source
  S->>D: Insert run, source artifact, running step
  S->>O: Edit image using model capabilities
  O-->>S: Image bytes and retry count
  S->>F: Store generated artifact
  S->>D: Complete step and run with telemetry
  S-->>W: Validated run details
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

A run currently requests exactly one iteration, but the one-to-many step relationship supports later timelines and branches. Artifacts store display metadata and an internal relative storage path; public responses expose generated IDs and API URLs only.

## Boundaries

- **Frontend:** route-like view state, upload preview, theme, API response validation, and result presentation.
- **Backend:** request validation, secrets, model capabilities, retries, orchestration, persistence, and safe errors.
- **Storage:** `data/sources`, `data/generated`, and `data/temporary`; all paths are root-confined.
- **Public API:** camelCase UTC contracts. Database rows and absolute paths never cross this boundary.
- **Tool hub:** `/api/tool-manifest`, `/health`, `/ready`, and future run polling provide discovery without direct SQLite access.
