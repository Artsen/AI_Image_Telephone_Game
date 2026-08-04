# Image Telephone

Image Telephone v2 is a local-first image replication workspace. Start from a PNG, JPEG, or WebP upload or generate the first frame from a text prompt. Every result becomes the next edit input while artifacts, exact prompt/settings snapshots, costs, and telemetry are saved in managed local storage and SQLite.

The original Streamlit prototype is preserved under [`legacy/streamlit`](legacy/streamlit) and at the `streamlit-v1` Git tag.

## Quick start

Requirements: Python 3.12+ and Node.js 20+. Generation needs an OpenAI API key;
local exports do not. MP4 additionally needs an optional FFmpeg build with `libx264`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r apps\api\requirements-dev.txt
npm install
Copy-Item .env.example .env
npm run dev
```

Set `OPENAI_API_KEY` in `.env`, or enter a temporary key in the browser. Temporary keys remain only in page and API request memory. Open <http://127.0.0.1:5173>.

Separate processes are available through `npm run dev:api` and `npm run dev:web`.

## Quality commands

```powershell
npm run format
npm run format:check
npm run lint
npm run typecheck
npm test
npm run test:e2e
npm run build
npm run check
```

See [getting started](docs/getting-started.md), [architecture](docs/architecture.md),
[API contracts](docs/api-contracts.md), [media exports](docs/media-and-sequence-exports.md),
[prompt phases and AI assistance](docs/prompt-phases-and-assistance.md),
[candidate sets and branch promotion](docs/candidate-sets-and-branch-promotion.md),
[FFmpeg setup](docs/ffmpeg-setup.md), [privacy](docs/persistence-and-privacy.md),
[testing](docs/testing.md), and the [roadmap](docs/roadmap.md).

## Workflow

Plan one or more named prompt phases totaling up to 50 provider operations, review the pricing
estimate and optional spending limit, then watch outputs arrive in the live grid. Each result
records its exact phase and prompt snapshots. Terminal runs can add a new phase from the latest
successful output. Optional AI assistance proposes structured initial or relative-edit prompts;
it never applies a suggestion without explicit acceptance.

An added phase can begin with a candidate set of two to four independent edits. Results arrive
progressively, pause at an explicit decision, and only the selected frame becomes the next
telephone step. Any completed choice can also be promoted to an independently stored branch.

Compare any two frames with side-by-side, wipe, overlay, and absolute-difference views. Local perceptual analysis calculates a versioned Drift Index for an entire run or lineage path without making provider requests. Any successful frame can start an independently stored branch with its own prompt, settings, telemetry, and continuation lifecycle.

Telemetry is exportable as JSON or one-row-per-attempt CSV. Cost values are estimates based
on recorded usage and the app's pricing catalog. Your OpenAI invoice is the billing source of
truth.

The Exports workspace converts run-local or full lineage-path sequences into MP4, GIF,
animated WebP, PNG/JPEG contact sheets, and versioned ZIP packages. These jobs are local,
persist progress across refresh, support cancellation/retry, and create no provider cost.
