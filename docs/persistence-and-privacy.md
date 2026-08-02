# Persistence and privacy

SQLite stores run settings, logical steps, safe provider attempt status, request IDs, optional provider-reported token counts, versioned estimated costs, budgets, and cooperative stop state. Initialization adds missing columns and tables in place. Historical pricing and usage remain null rather than being fabricated.

API keys are accepted from the environment or a transient request header. They are never written to SQLite, artifacts, telemetry exports, logs, browser storage, or API responses. Provider response bodies and authorization headers are not retained. Managed artifact paths stay private to the repository/storage boundary; public contracts expose IDs and controlled URLs.

On restart, running attempts and steps are marked interrupted. A persisted stop request resolves to canceled; other active runs resolve to failed. No paid work automatically resumes. Existing successful outputs, costs, usage, and attempts remain available for an explicit continuation or retry.
