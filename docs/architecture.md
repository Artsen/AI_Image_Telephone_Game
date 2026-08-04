# Architecture

## Run origins and operations

Runs declare one `originType`: `uploadedImage`, `textPrompt`, or `branch`. Uploaded and branch runs own a source artifact; prompt runs intentionally have no source file or source artifact.

Every logical step declares one immutable `operation` and settings snapshot. Uploaded and branch runs use `edit` for every step. A prompt run starts with `generate` using `initialPrompt`, then uses `edit` with the previous output and `iterationPrompt`. Retries reuse the saved step snapshot.

`ImageGenerationSettings` is normalized against the model capability registry, stored on the run, and copied to each step. Provider dispatch, storage verification, telemetry, and UI controls consume the same contract.

## v2.2 migration

Startup adds origin, operation, prompt, and settings columns, then transactionally rebuilds `runs` and `steps` so source and input keys can be null. Existing roots become `uploadedImage`, branch-provenance runs become `branch`, existing steps become `edit`, and the prior prompt becomes `iterationPrompt`. IDs, artifacts, comparisons, jobs, and lineage are preserved. A foreign-key check completes the idempotent migration.

## System context

```mermaid
flowchart LR
  User[Local user] --> Web[React workspace]
  Web -->|Validated JSON and multipart| API[FastAPI public boundary]
  API --> Services[Generation, lineage, and analysis services]
  Services --> Pricing[Versioned pricing catalog]
  Services --> Provider[OpenAI image edit API]
  Services --> Storage[Managed data storage]
  Services --> Repo[SQLite repositories]
  Hub[Future Artsen tool hub] -. manifest, health, runs .-> API
```

The browser owns interaction state and renders only public contracts. FastAPI owns validation and error normalization. Services orchestrate work without knowing HTTP details. Repositories map domain concepts to SQLite, while `StorageService` is the only component allowed to resolve artifact paths.

## Export pipeline

```mermaid
flowchart LR
  Sequence[Sequence projection] --> Snapshot[Immutable export snapshot]
  Snapshot --> Frames[(export_frames)]
  Snapshot --> Job[mediaExport local job]
  Job --> Renderer[Shared frame renderer]
  Renderer --> Pillow[Pillow GIF/WebP/contact sheet]
  Renderer --> FFmpeg[Optional FFmpeg MP4]
  Frames --> ZIP[zipfile sequence package]
  Pillow --> Validate[Output validation]
  FFmpeg --> Validate
  ZIP --> Validate
  Validate --> Storage[data/exports]
  Storage --> History[Export history and download]
```

Export and drift jobs share the generic local-job contract but run in separate bounded worker
pools. Export settings and ordered frame metadata are committed before execution. Encoders read
only that snapshot and resolve source files through managed storage.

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
  loop Until requested count, stop, budget, or failure
    S->>D: Check persistent stop and estimated budget
    S->>D: Insert logical step and running attempt
    S->>O: Edit latest successful artifact
    O-->>S: Image, request ID, optional usage
    S->>D: Persist every attempt and retry delay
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
  STEP ||--o{ GENERATION_ATTEMPT : records
  RUN ||--o{ RUN : branches
  ARTIFACT ||--o{ COMPARISON : side_A
  ARTIFACT ||--o{ COMPARISON : side_B
  RUN ||--o{ LOCAL_JOB : analyzes
  RUN ||--o{ EXPORT : sources
  EXPORT ||--o{ EXPORT_FRAME : snapshots
  EXPORT ||--o{ LOCAL_JOB : processes
  RUN ||--o{ CANDIDATE_BATCH : decides
  CANDIDATE_BATCH ||--|{ CANDIDATE : contains
  CANDIDATE ||--o{ CANDIDATE_ATTEMPT : records
  CANDIDATE ||--o| ARTIFACT : produces
```

A run owns an ordered sequence. A step index is one logical telephone iteration; provider and user retries add attempts to that step rather than duplicate result frames. Step settings and pricing versions are snapshotted. Artifacts store display metadata and an internal relative storage path; public responses expose IDs and API URLs only.

Lineages are stable run groups rather than derived trees. Branches physically copy the selected successful artifact through `StorageService`, then snapshot their source provenance. Sequence projection is deterministic and shared by Compare, drift jobs, and future exports. Parent deletion sets live parent references to null while retaining snapshots and descendant files.

Candidate batches are immutable decision snapshots attached to a single logical step. Their
sequential provider calls run in a dedicated bounded pool. Selection atomically converts one
candidate artifact into the step output; projections continue to ignore every unselected
candidate. Candidate promotion copies the image before creating its child run, matching ordinary
branch deletion guarantees.

## Perceptual analysis

Analysis normalizes each image to a 512 x 512 RGB canvas using Lanczos contain scaling, centered on neutral gray. Luminance drives SSIM, pHash, and edge comparison. Color histograms and RGB mean absolute difference use the same normalized canvas.

The versioned `drift-v1` index is:

```text
100 * (0.40 * (1 - SSIM)
     + 0.25 * pHashNormalized
     + 0.20 * colorDistance
     + 0.15 * (1 - edgeSimilarity))
```

Normalization is versioned as `contain-512-srgb-gray-v1`. Comparisons are durable and unique per canonical artifact pair plus both versions. Local drift jobs calculate each lineage frame against its predecessor and root source, reuse cached rows, expose partial results, honor cancellation between pairs, and do not enter the provider adapter.

## Recovery

Workers are process-local and runs continue independently of browser navigation or refresh. On startup, active attempts and steps become safely interrupted. Runs with a persisted stop request become canceled; other queued/running runs become failed. Candidate recovery then restores a partial decision to `awaitingSelection` when a paid candidate artifact exists, or marks it failed for explicit retry when none exists. Paid work never automatically restarts. Local analysis jobs also become explicitly failed after interruption and can be restarted without recomputing cached comparisons. Completed outputs, costs, usage, and attempt history remain intact.

## Boundaries

- **Frontend:** route-like view state, upload preview, theme, API response validation, and result presentation.
- **Backend:** request validation, secrets, model/export capabilities, centralized retries, pricing, budget admission, orchestration, persistence, exports, and safe errors.
- **Storage:** `data/sources`, `data/generated`, `data/candidates`, `data/exports`, and `data/temporary`; all paths are root-confined.
- **Public API:** camelCase UTC contracts. Database rows and absolute paths never cross this boundary.
- **Tool hub:** `/api/tool-manifest`, `/health`, `/ready`, and future run polling provide discovery without direct SQLite access.
