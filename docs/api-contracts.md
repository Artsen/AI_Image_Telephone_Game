# API contracts

## Origin-aware creation

- `POST /api/runs/from-image` accepts multipart input and creates an `uploadedImage` draft.
- `POST /api/runs/from-prompt` accepts `initialPrompt`, `iterationPrompt`, `iterations`, and `settings` and creates a `textPrompt` draft with nullable source fields.
- `POST /api/runs` remains a deprecated alias for `/from-image` during the compatibility window.

Settings contain model, quality, size mode/resolved size, optional dimensions, output format/compression, background, and moderation. Steps expose `operation`, nullable `inputArtifactId`, and the immutable settings snapshot. Sequence responses expose origin, first operation, source presence, generated count, and an explicit source or first-generated-frame drift baseline.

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
| `POST`   | `/api/runs/{id}/branches`                       | Create a draft branch from a successful frame          |
| `GET`    | `/api/runs/{id}/lineage`, `/api/lineages/{id}`  | Read a lineage tree                                    |
| `GET`    | `/api/runs/{id}/sequence?scope=...`             | Project run-local or lineage-path frames               |
| `POST`   | `/api/comparisons`                              | Calculate or reuse a local frame comparison            |
| `POST`   | `/api/runs/{id}/drift-analysis`                 | Queue durable local previous/source comparisons        |
| `GET`    | `/api/runs/{id}/drift-series`                   | Read partial or complete drift results                 |
| `GET`    | `/api/local-jobs/{id}`                          | Read local analysis progress                           |
| `POST`   | `/api/local-jobs/{id}/cancel`                   | Request local analysis cancellation                    |
| `GET`    | `/api/runs`, `/api/runs/{id}`                   | List or reopen saved runs                              |
| `GET`    | `/api/runs/{id}/steps`, `/api/runs/{id}/status` | Ordered detail and compact progress                    |
| `GET`    | `/api/runs/{id}/telemetry`                      | Run, usage, cost, step, and attempt telemetry          |
| `GET`    | `/api/runs/{id}/telemetry.json`                 | Versioned telemetry download                           |
| `GET`    | `/api/runs/{id}/telemetry.csv`                  | Escaped one-row-per-attempt download                   |
| `DELETE` | `/api/runs/{id}`                                | Delete metadata and managed files                      |
| `GET`    | `/api/artifacts/{id}/content`, `/download`      | Controlled artifact access                             |
| `GET`    | `/api/export-capabilities`                      | Safe local encoder capabilities and limits             |
| `POST`   | `/api/runs/{id}/exports`                        | Snapshot and queue a local media export                |
| `GET`    | `/api/exports`, `/api/runs/{id}/exports`        | Export history globally or for one live source run     |
| `GET`    | `/api/exports/{id}`                             | Export, artifact, frame snapshot, and generic job      |
| `GET`    | `/api/exports/{id}/content`, `/download`        | Inline preview or attachment download                  |
| `POST`   | `/api/exports/{id}/cancel`, `/retry`            | Persist cancellation or retry the saved snapshot       |
| `DELETE` | `/api/exports/{id}`                             | Transactionally delete export metadata and output      |
| `POST`   | `/api/exports/preview`                          | Render one bounded frame without persistence           |

`POST /api/runs` accepts `image`, `name`, `prompt`, `model`, `iterations` (1-50), `size`, `quality`, `outputFormat`, and optional `estimatedBudgetMicroUsd`. Start, continue, and retry accept an optional `X-OpenAI-API-Key`; it is never returned or persisted. Artifact paths, prior outputs, and attempt numbers are always resolved server-side.

Money is canonical integer micro-USD. Decimal USD fields are presentation helpers. `auto` estimates return minimum and maximum values. Usage remains null when the provider does not return it. A step cost basis is `providerUsage`, `catalogEstimate`, `mock`, or `unavailable`; every historical value retains its pricing version.

Run statuses are `draft`, `queued`, `running`, `completed`, `failed`, and `canceled`. Attempt statuses are `running`, `retrying`, `succeeded`, and `failed`. Active runs reject duplicate execution, continuation, retry, and deletion with `409`. Stop requests are idempotent.

Errors use `{ "error": { "code", "message", "requestId", "details" } }`. Stack traces, provider bodies, authorization data, storage paths, and keys remain private.

## Lineage and sequence contracts

Every run has a stable `lineageId`. A branch snapshots `parentRunId`, the original source artifact ID, parent run ID/name, source step index/label, and `branchedAt`. Its source bytes are copied to a new managed source artifact; generation, telemetry, continuation, and deletion are independent.

`scope=run` projects the source plus successful generated frames. `scope=lineagePath` walks the selected run's ancestor path and truncates each ancestor at the chosen branch frame. The child's copied source is intentionally omitted because it duplicates the branch frame. `boundaries` identify branch transitions. If an ancestor was deleted, projection begins at the earliest preserved branch source and returns `complete: false` with a warning. This ordered frame-reference contract is also the input boundary planned for media exports.

## Local comparison contracts

`POST /api/comparisons` accepts `artifactAId` and `artifactBId`. Results are cached by canonical artifact pair, `metricVersion`, and `normalizationVersion`. `cached` reports whether the request reused an existing row. Comparison and drift endpoints never invoke the image provider and never change generation usage or cost telemetry.

Local jobs use kinds `driftAnalysis` and `mediaExport` and expose total/completed items,
progress percent, stage, message, safe error code/message, cancellation, and timestamps. Restart
recovery marks queued/running work failed as interrupted. Drift can reuse cached pairs; export
retry reuses the immutable `export_frames` snapshot.

Export settings are a discriminated union on `format`: `mp4`, `gif`, `animatedWebp`,
`contactSheet`, or `sequenceZip`. Shared fields define sequence scope/range, resolution, fit,
background, timing, overlays, and output name; each format accepts only its bounded options.

# Prompt phase endpoints

- `GET /api/runs/{runId}/phases` returns the ordered persisted plan.
- `POST /api/runs/{runId}/phases` appends a phase and can start it immediately.
- `PATCH /api/runs/{runId}/phases/{phaseId}` edits a planned phase using `expectedRevision`.
- `DELETE /api/runs/{runId}/phases/{phaseId}` deletes only unstarted planned work.
- `POST /api/prompt-improvements` creates an opt-in structured suggestion.
- `GET /api/runs/{runId}/prompt-improvements` returns safe stored suggestion records.
- `POST /api/prompt-improvements/{id}/accept` explicitly applies or associates a suggestion.
- `POST /api/prompt-improvements/{id}/reject` records rejection without changing prompt text.
- `DELETE /api/prompt-improvements/{id}` deletes the assistance record; step snapshots remain.

The legacy `prompt`, `iterationPrompt`, `iterations`, and `/continue` fields remain supported.
New clients should send a `phases` array. Multipart image creation sends that array as JSON in
the `phases` form field.
