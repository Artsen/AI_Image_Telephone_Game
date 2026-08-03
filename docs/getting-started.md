# Getting started

## Starting a run

Choose **Start from an image** to upload PNG, JPEG, or WebP and edit it on every step. Choose **Start from a prompt** to generate the first image from the initial prompt; the iteration prompt applies from step 2 onward. Results appear in the grid as each sequential request completes. Terminal runs can add another loop from the latest successful output.

Advanced controls come from `/api/config`. JPEG and WebP expose compression; PNG does not. GPT Image 2 exposes auto and opaque backgrounds, not transparency.

## Requirements

- Python 3.12 or newer
- Node.js 20 or newer with npm
- An OpenAI API key for real generation

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r apps\api\requirements-dev.txt
npm install
Copy-Item .env.example .env
```

Configure `OPENAI_API_KEY` in `.env`, or leave it blank and enter a temporary key in the prepare view. Start both processes with `npm run dev`. The web workspace is at `http://127.0.0.1:5173`; the API is at `http://127.0.0.1:8000`.

`npm run dev:api` and `npm run dev:web` start services separately. The combined launcher forwards output and terminates both process trees on interruption.

For deterministic local browser testing, set `IMAGE_TELEPHONE_MOCK_GENERATION=true`. The workspace displays a mock-mode warning and does not request a key. Ordinary steps copy the input as the simulated response; candidate slots apply stable, visible variations so the decision interface can be tested. Prompts do not trigger an OpenAI request in this mode.
