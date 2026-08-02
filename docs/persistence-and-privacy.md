# Persistence and privacy

SQLite stores run settings, lineage and branch provenance, logical steps, safe provider attempt status, request IDs, optional provider-reported token counts, versioned estimated costs, budgets, cooperative stop state, cached comparisons, and local analysis jobs. Initialization adds missing columns and tables in place and deterministically assigns a lineage to older runs. Historical pricing and usage remain null rather than being fabricated.

API keys are accepted from the environment or a transient request header. They are never written to SQLite, artifacts, telemetry exports, logs, browser storage, or API responses. Provider response bodies and authorization headers are not retained. Managed artifact paths stay private to the repository/storage boundary; public contracts expose IDs and controlled URLs.

On restart, running attempts and steps are marked interrupted. A persisted stop request resolves to canceled; other active runs resolve to failed. No paid work automatically resumes. Existing successful outputs, costs, usage, and attempts remain available for an explicit continuation or retry.

Deleting a run stages and removes only that run's managed files, comparison rows referencing those artifacts, and jobs scoped to that run. Descendant runs remain usable because branch sources are independent copies. Their live parent reference becomes null, while immutable parent ID/name/frame snapshots remain available for history and recovery messaging.

Comparison analysis is entirely local. Images are decoded from managed storage and normalized in process; no prompt, image, or metric is sent to OpenAI. Drift metrics are descriptive estimates, not quality, semantic correctness, or prompt-faithfulness judgments.
