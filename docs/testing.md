# Testing

`npm run check` runs formatting checks, ESLint/Ruff, TypeScript, Vitest, Pytest, and production builds. `npm run test:e2e` runs desktop and Pixel 7 Playwright projects against a delayed mock provider and includes axe scans.

Backend coverage includes catalog resolution, integer monetary precision, auto uncertainty, usage fallback, in-place migration, durable attempts, retry guidance, permanent failures, queued cancellation, stop-after-current, budget admission, logical retry identity, telemetry totals, CSV escaping, export privacy, and restart recovery. Frontend coverage includes estimate debounce, advanced settings, mock estimates, budget controls, progressive results, continuation, attempt disclosure, missing usage, request-ID copy, exports, deletion, and historical payload defaults.

Mock environment controls are `IMAGE_TELEPHONE_MOCK_GENERATION`, `IMAGE_TELEPHONE_MOCK_DELAY_MS`, `IMAGE_TELEPHONE_MOCK_TRANSIENT_FAILURES`, and `IMAGE_TELEPHONE_MOCK_PERMANENT_FAILURE`. They are runtime/test configuration only and are not exposed as ordinary workspace controls.

A real smoke test requires `OPENAI_API_KEY`. Keep it to two low-quality 1024x1024 steps, inspect persisted request IDs and usage when returned, and never print the key. Mock mode is authoritative for stop, budget, retry, and persistence scenarios.
