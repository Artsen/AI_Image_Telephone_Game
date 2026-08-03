# Testing

## Prompt-origin coverage

Coverage asserts nullable source/input persistence, generate-then-edit dispatch, prompt snapshots, deterministic mock output, actual JPEG storage, custom-size rejection, baseline metadata, and idempotent migration.

`npm run check` runs formatting checks, ESLint/Ruff, TypeScript, Vitest, Pytest, and production builds. `npm run test:e2e` runs desktop and Pixel 7 Playwright projects against a delayed mock provider and includes axe scans.

Backend coverage includes catalog resolution, integer monetary precision, auto uncertainty, usage fallback, in-place migration, durable attempts, retry guidance, permanent failures, queued cancellation, stop-after-current, budget admission, logical retry identity, telemetry totals, CSV escaping, export privacy, restart recovery, physical branch copying, nested sequence projection, parent deletion, comparison caching, metric directionality, and full drift jobs. Frontend coverage includes estimate debounce, advanced settings, mock estimates, budget controls, progressive results, continuation, attempt disclosure, missing usage, request-ID copy, exports, deletion, historical payload defaults, comparison modes, metrics, and branch settings.

Playwright uses API port `8011` to avoid coupling tests to a developer's default-port process. Its desktop and Pixel 7 projects cover a real mock-generated branch, local drift analysis, lineage rendering, and the existing lifecycle workflows. No paid request is required.

Mock environment controls are `IMAGE_TELEPHONE_MOCK_GENERATION`, `IMAGE_TELEPHONE_MOCK_DELAY_MS`, `IMAGE_TELEPHONE_MOCK_TRANSIENT_FAILURES`, and `IMAGE_TELEPHONE_MOCK_PERMANENT_FAILURE`. They are runtime/test configuration only and are not exposed as ordinary workspace controls.

A real smoke test requires `OPENAI_API_KEY`. Keep it to two low-quality 1024x1024 steps, inspect persisted request IDs and usage when returned, and never print the key. Mock mode is authoritative for stop, budget, retry, and persistence scenarios.
