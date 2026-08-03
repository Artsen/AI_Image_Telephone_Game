# Persistence and privacy

SQLite stores run settings, lineage and branch provenance, logical steps, safe provider attempt status, request IDs, optional provider-reported token counts, versioned estimated costs, budgets, cooperative stop state, cached comparisons, generic local jobs, export records, and immutable export-frame snapshots. Image and media bytes remain in managed storage rather than SQLite. Initialization adds missing columns and tables in place and deterministically assigns a lineage to older runs. Historical pricing and usage remain null rather than being fabricated.

API keys are accepted from the environment or a transient request header. They are never written to SQLite, artifacts, telemetry exports, logs, browser storage, or API responses. Provider response bodies and authorization headers are not retained. Managed artifact paths stay private to the repository/storage boundary; public contracts expose IDs and controlled URLs.

On restart, running attempts and steps are marked interrupted. A persisted stop request resolves to canceled; other active runs resolve to failed. No paid work automatically resumes. Existing successful outputs, costs, usage, and attempts remain available for an explicit continuation or retry.

Deleting a run stages and removes only that run's managed files, comparison rows referencing those artifacts, and jobs scoped to that run. Descendant runs remain usable because branch sources are independent copies. Their live parent reference becomes null, while immutable parent ID/name/frame snapshots remain available for history and recovery messaging.

Completed export outputs and history snapshots are independent results. Source-run deletion nulls the
live source and artifact references while preserving names, lineage, settings, frame metadata, and
the managed export. Active exports block source-run deletion. Failed/canceled history can remain,
but retry is unavailable after required artifacts disappear. Export deletion uses the same staged,
transactional restoration approach as run deletion.

Comparison analysis is entirely local. Images are decoded from managed storage and normalized in process; no prompt, image, or metric is sent to OpenAI. Drift metrics are descriptive estimates, not quality, semantic correctness, or prompt-faithfulness judgments.

Media export is also entirely local. Manifests can include prompt snapshots only when requested,
but never include keys, authorization headers, raw provider responses, absolute paths, or SQLite.
Temporary frames and partial outputs are cleaned on success, failure, cancellation, and recovery.

# Prompt assistance records

Prompt assistance persists prompt text, the structured suggestion, acceptance disposition,
safe request metadata, token usage, estimated cost, latency, and version identifiers in SQLite.
Temporary and environment API keys, raw provider responses, and base64 image context are never
stored. Image context is created in memory from a successful run-owned artifact, downscaled, and
sent only for the requested assistance call. Responses requests set `store=false`.
