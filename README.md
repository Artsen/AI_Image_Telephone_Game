# Image Telephone

Image Telephone v2 is a local-first image replication workspace. This foundation release accepts one PNG, JPEG, or WebP source, sends one edit through the official OpenAI Python SDK, saves both artifacts in managed local storage, and records run telemetry in SQLite.

The original Streamlit prototype is preserved under [`legacy/streamlit`](legacy/streamlit) and at the `streamlit-v1` Git tag.

## Quick start

Requirements: Python 3.12+, Node.js 20+, and an OpenAI API key.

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

See [getting started](docs/getting-started.md), [architecture](docs/architecture.md), [API contracts](docs/api-contracts.md), [privacy](docs/persistence-and-privacy.md), [testing](docs/testing.md), and the [roadmap](docs/roadmap.md).

## Scope

This first v2 slice intentionally performs one generation step. Iterative telephone runs, branching, comparisons, export packages, cost tracking, and advanced history tools belong in later releases.
