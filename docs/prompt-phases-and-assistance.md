# Prompt phases and AI assistance

Version 2.4 introduces ordered prompt phases. A phase has a stable ID, ordinal, name,
relative edit prompt, requested step count, inclusive step range, revision, lifecycle status,
and observed telemetry. Uploaded-image and branch runs begin phase work at step 1. A
prompt-origin run reserves step 1 for the initial `generate` operation, so its first phase begins
at step 2. A run can contain at most 50 provider operations; prompt-origin runs therefore allow
at most 49 phase edit steps.

Every edit step saves `phaseId`, `phaseStepIndex`, `phaseNameSnapshot`,
`phaseOrdinalSnapshot`, and its exact `promptSnapshot`. Retry uses those immutable snapshots.
Only `planned` phases can be edited or deleted. Updates require `expectedRevision`; stale
updates return `phase_conflict`. Starting work changes the phase to `active`; stopping pauses it,
provider failure marks it failed, and its last successful step marks it completed. Adding a phase
to a terminal run can start it immediately from the latest successful artifact.

## Prompt assistance

Prompt assistance is optional and uses the OpenAI Responses API with Pydantic Structured
Outputs, no tools, `store=false`, bounded output, and centralized retry handling. The default is
the cost-sensitive `gpt-5.6-luna` model with low reasoning effort. Iteration assistance can send
a trusted run-owned successful frame as a downscaled 512-pixel JPEG with `detail: low`.

Suggestions never overwrite prompt text. A result is persisted as pending and must be accepted,
accepted after editing, rejected, or left unused. Records contain the original and improved text,
structured summary, safe provider request ID, token usage, estimated text-model cost, latency,
retry count, model/template/pricing versions, and a safe refusal or error. API keys, raw provider
responses, and base64 image data are never stored.

Text pricing is versioned independently as `openai-text-2026-08-03`: $1.00 per million input
tokens, $0.10 per million cached input tokens, and $6.00 per million output tokens. Reasoning
tokens are reported separately when available and are already part of output token accounting.

OpenAI documentation was verified on 2026-08-03:

- [gpt-5.6-luna model](https://developers.openai.com/api/docs/models/gpt-5.6-luna)
- [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Images and vision](https://developers.openai.com/api/docs/guides/images-vision)
- [Data controls](https://developers.openai.com/api/docs/guides/your-data)

## Local deterministic fixtures

With `IMAGE_TELEPHONE_MOCK_GENERATION=true`, prompt assistance makes no provider request.
Include `[mock-refusal]`, `[mock-failure]`, or `[mock-transient]` in a prompt to exercise the
refusal, stored failure, or successful retry paths.
