# Testing

`npm test` runs Vitest component/contract behavior and Pytest backend coverage. Backend tests use injected provider and job-runner boundaries to cover sequential chaining, progressive counters, failure stopping, continuation, duplicate workers, recovery, deletion isolation, upload validation, storage safety, retries, and secret redaction.

`npm run test:e2e` starts the API with delayed mock generation plus Vite, runs three visibly progressive steps, appends two, refreshes, deletes the run, verifies History, checks console output, and scans primary views with axe-core.

`npm run check` is the non-paid repository gate: formatting, linting, type checking, unit tests, and production builds. It does not call OpenAI. A real provider smoke test is intentionally manual because it incurs cost and requires account access.
