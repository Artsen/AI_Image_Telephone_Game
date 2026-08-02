# Image Telephone

Image Telephone v2 is a local-first image replication workspace. It turns one PNG, JPEG, or WebP source into a sequential telephone run: every generated image becomes the next step's input, while artifacts and telemetry are saved in managed local storage and SQLite.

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

## Workflow

Choose 1 to 50 iterations, watch outputs arrive in the live grid, and select any frame for preview and telemetry. Completed, failed, and canceled runs can append more steps from their latest successful output. Runs and all exclusively owned files can be deleted from the workspace or History.

Branching, comparisons, export packages, cost tracking, cancellation controls, and advanced history tools remain deferred.
