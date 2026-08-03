# Pricing and cost estimates

## Prompt origins and capabilities

Capabilities and pricing were rechecked against the official OpenAI GPT Image 2 model, image generation guide, Images API reference, and pricing page on **2026-08-02**.

A prompt-origin estimate represents one `generate` followed by `N - 1` edits. Image and branch estimates represent `N` edits. Input token charges cannot be known before provider usage returns and remain excluded from preflight estimates. Custom estimates scale the catalog square-output estimate by pixel area.

Verified controls are quality auto/low/medium/high; PNG/JPEG/WebP with compression only for JPEG/WebP; auto/opaque backgrounds; generate-only auto/low moderation; and one output. Custom edges must be multiples of 16, no edge may exceed 3840, aspect ratio is at most 3:1, and total area is 655,360 to 8,294,400 pixels. GPT Image 2 does not support transparent backgrounds, and `input_fidelity` is omitted because the model always uses high fidelity. Outputs above 2560 x 1440 total pixels are labeled experimental.

## Catalog

Pricing is checked into `apps/api/app/services/pricing.py`; startup and normal requests never fetch the internet. The current entry is `openai-gpt-image-2-2026-08-02`, verified on 2026-08-02 against the official [OpenAI API pricing](https://developers.openai.com/api/docs/pricing#image-generation) and [image generation cost guide](https://developers.openai.com/api/docs/guides/image-generation#cost-and-latency).

The catalog records provider, model, version, currency, effective and verification dates, per-million-token rates, explicit quality/size output estimates, and a source note. Monetary values use integer micro-US dollars. Updating pricing requires adding a new immutable entry, changing the model's current-version pointer, updating verification documentation, and adding regression tests. Never edit an old version used by persisted records.

Verified GPT Image 2 standard rates are $5.00/M text input tokens, $1.25/M cached text input tokens, $8.00/M image input tokens, $2.00/M cached image input tokens, and $30.00/M image output tokens. Published output-only estimates for the supported explicit sizes range from $0.005 to $0.211 by quality and size.

## Estimate basis

Calculation priority is provider-reported token usage with the saved pricing version, then the saved catalog quality/size estimate, then unavailable. Mock mode is always zero. Provider usage can improve an estimate but does not reveal the user's invoice, discounts, account adjustments, or final billing.

`auto` size or quality returns a range across applicable checked-in values. Pre-run estimates exclude prompt and input-image tokens because those are not known reliably before the edit. Catalog fallback costs remain incomplete for the same reason. Historical step values never recalculate against a newer catalog.

Cost values are estimates based on recorded usage and the app's pricing catalog. Your OpenAI invoice is the billing source of truth.

## Limits, stopping, and retries

The optional estimated spending limit is an application-side admission check, not an OpenAI account limit. Before each new step, the service adds the conservative next-step catalog estimate to accumulated estimated cost. If it could exceed the limit, the run stops before another request. It cannot undo an already-sent request, and provider billing may differ.

Queued stop requests cancel immediately in SQLite. Running stops are cooperative: the current provider request and its automatic retries finish, a successful output is preserved, and no next step starts. One step index is one logical iteration. User retry retains the saved input, prompt, model, size, quality, format, and index while adding a durable attempt.

`telemetry.json` contains a versioned summary plus steps and attempts. `telemetry.csv` contains one row per attempt, with the logical step cost repeated for context. Neither includes image bytes, keys, authorization data, raw responses, storage paths, or absolute paths.
