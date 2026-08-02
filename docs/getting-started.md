# Getting started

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

For deterministic local browser testing, set `IMAGE_TELEPHONE_MOCK_GENERATION=true`. The workspace displays a mock-mode warning, does not request a key, and copies each input as the simulated response. Prompts are ignored and no OpenAI request occurs in this mode.
