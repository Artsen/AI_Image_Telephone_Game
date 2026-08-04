# Testing

## Prompt-origin coverage

Coverage asserts nullable source/input persistence, generate-then-edit dispatch, prompt snapshots, deterministic mock output, actual JPEG storage, custom-size rejection, baseline metadata, and idempotent migration.

`npm run check` runs formatting checks, ESLint/Ruff, TypeScript, Vitest, Pytest, and production builds. `npm run test:e2e` runs desktop and Pixel 7 Playwright projects against a delayed mock provider and includes axe scans.

Backend coverage includes catalog resolution, integer monetary precision, auto uncertainty, usage fallback, in-place migration, durable attempts, retry guidance, permanent failures, queued cancellation, stop-after-current, budget admission, logical retry identity, telemetry totals, CSV escaping, export privacy, restart recovery, physical branch copying, nested sequence projection, parent deletion, comparison caching, metric directionality, full drift jobs, runtime encoder probes, immutable export snapshots, shared rendering, GIF/MP4/contact-sheet/ZIP outputs, manifests, source deletion, and managed cleanup. Frontend coverage includes estimate debounce, advanced settings, mock estimates, budget controls, progressive results, continuation, attempt disclosure, missing usage, request-ID copy, export capabilities/settings/progress/history, reduced motion, deletion, historical payload defaults, comparison modes, metrics, and branch settings.

Candidate coverage asserts deterministic visual variation, progressive 2-4 slot batches,
sequence exclusion before selection, transactional single-winner commitment, continuation from the
winner, partial failure, retry-missing-only behavior, comparison compatibility, candidate branch
deletion independence, telemetry/export provenance, and interruption recovery without automatic
paid retries. The decision component covers comparison, selection confirmation, and serialized
promotion controls.

Playwright uses API port `8011` to avoid coupling tests to a developer's default-port process. Its desktop and Pixel 7 projects cover a real mock-generated branch, local drift analysis, lineage rendering, and the existing lifecycle workflows. No paid request is required.

Mock environment controls are `IMAGE_TELEPHONE_MOCK_GENERATION`, `IMAGE_TELEPHONE_MOCK_DELAY_MS`, `IMAGE_TELEPHONE_MOCK_TRANSIENT_FAILURES`, `IMAGE_TELEPHONE_MOCK_PERMANENT_FAILURE`, and `IMAGE_TELEPHONE_MOCK_CANDIDATE_FAILURE_SLOTS`. The last value is a comma-separated list of one-based candidate ordinals. They are runtime/test configuration only and are not exposed as ordinary workspace controls.

Default CI does not require FFmpeg. Adapter/capability tests cover its absence, while local
environments with `libx264` run the real three-frame MP4 smoke. Pillow always produces real GIF
and contact-sheet fixtures; animated WebP tests run only when the installed build passes the
two-frame capability probe. ZIP tests inspect safe paths and both manifests.

A real smoke test requires `OPENAI_API_KEY`. Keep it to two low-quality 1024x1024 steps, inspect persisted request IDs and usage when returned, and never print the key. Mock mode is authoritative for stop, budget, retry, and persistence scenarios.
