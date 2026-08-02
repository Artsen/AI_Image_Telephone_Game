# Testing

`npm test` runs Vitest component/contract behavior and Pytest backend coverage. Backend tests use an injected provider mock and cover liveness, readiness, manifest, capabilities, upload validation, storage safety, persistence, retry classification, secret redaction, and failure integrity.

`npm run test:e2e` starts the API with explicit mock generation plus Vite, uploads `e2e/fixtures/source.png`, renders the result, refreshes, reopens history, checks console output, and scans primary views with axe-core.

`npm run check` is the non-paid repository gate: formatting, linting, type checking, unit tests, and production builds. It does not call OpenAI. A real provider smoke test is intentionally manual because it incurs cost and requires account access.
