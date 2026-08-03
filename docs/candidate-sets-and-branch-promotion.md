# Candidate sets and branch promotion

Candidate sets add a deliberate decision point to an existing image-origin run. The server
derives the latest successful artifact, phase prompt, generation settings, and lineage context;
the browser supplies only the candidate count and an optional new phase. Two through four
candidates are supported, with four as the interface default.

## Execution model

Each candidate is one independent image edit request. The adapter is called once per candidate
with a single image result; the implementation never requests multiple outputs with `n`. Slots
run sequentially inside a batch, and batches use a dedicated bounded worker pool configured by
`IMAGE_TELEPHONE_CANDIDATE_WORKERS` (default `1`). A deterministic mock variation seed makes
every completed mock slot visibly distinct without changing ordinary mock generation.

The batch, candidate, attempt, prompt, source, and settings snapshots are persisted before the
worker starts. Candidate artifacts are stored under `data/candidates` and remain outside the
normal sequence while the batch is unresolved. Completed slots appear progressively in the
decision grid.

## State and recovery

```text
batch: queued -> running -> awaitingSelection -> resolved
                              |        |
                              |        +-> queued (retry missing only)
                              +-> canceled / failed

run/step: queued -> running -> awaitingSelection -> queued or completed
```

Cancellation is cooperative. The active request finishes, then unstarted slots become canceled.
If at least one candidate completed, it remains selectable. Failed or canceled slots can be
retried without reissuing completed paid work. On process restart, running candidate attempts are
marked interrupted. A batch with any completed candidates returns to `awaitingSelection`; a batch
with none becomes failed and explicitly retryable. Paid requests are never restarted
automatically.

## Selection and sequence membership

Selection is one SQLite transaction. It verifies the unresolved batch and completed candidate,
marks the batch resolved, converts the selected artifact to the logical step output, commits one
step, and updates the phase and run counters. If the phase has more work, the ordinary run worker
continues from that selected artifact. A second selection loses the transaction race and returns
`409 candidate_selection_invalid`.

Only the selected candidate enters run and lineage sequences, drift analysis, or sequence
exports. Unselected candidates remain in decision history and candidate telemetry. Export frame
snapshots preserve the selected candidate batch ID, candidate ID, ordinal, and original candidate
count.

## Cost accounting

`POST /api/candidate-estimates` returns per-candidate and full-batch ranges plus the projected
remaining phase cost. Every completed candidate adds its cost to the run once. The committed
logical step records the batch aggregate with `costBasis: candidateSet`; selection does not add
that aggregate to the run a second time. Budget admission requires capacity for the estimated
full set before creation and is checked again before each slot.

Provider request IDs, retries, usage, latency, errors, and cost are retained per candidate and per
attempt. JSON telemetry includes batch aggregates and immutable details. CSV telemetry uses
`rowType=candidateAttempt` for candidate provider attempts.

## Branch promotion

Any completed candidate, selected or unselected, can create a draft branch through
`POST /api/candidates/{candidateId}/branches`. Promotion copies the candidate image into a new
source artifact and snapshots the parent run, batch, candidate, ordinal, and source label. Branch
creation is intentionally one-at-a-time in the interface. The child source and provenance survive
deletion of the parent run.

## API summary

| Method | Path                                      | Purpose                                |
| ------ | ----------------------------------------- | -------------------------------------- |
| `POST` | `/api/candidate-estimates`                | Candidate-aware estimate               |
| `POST` | `/api/runs/{runId}/candidate-batches`     | Create and optionally start a decision |
| `GET`  | `/api/runs/{runId}/candidate-batches`     | Decision history                       |
| `GET`  | `/api/candidate-batches/{batchId}`        | Progressive batch status               |
| `GET`  | `/api/candidate-batches/{batchId}/frames` | Comparison-compatible candidate frames |
| `POST` | `/api/candidate-batches/{batchId}/cancel` | Stop after the active slot             |
| `POST` | `/api/candidate-batches/{batchId}/retry`  | Retry failed/canceled slots only       |
| `POST` | `/api/candidate-batches/{batchId}/select` | Transactionally commit one candidate   |
| `POST` | `/api/candidates/{candidateId}/branches`  | Promote a completed candidate          |

The provider integration was re-verified against official OpenAI image API and Python SDK
documentation on 2026-08-03. The app intentionally uses separate one-image edit calls even though
the API supports an output count parameter.
