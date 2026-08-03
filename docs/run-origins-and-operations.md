# Run origins and operations

Runs originate from `uploadedImage`, `textPrompt`, or `branch`. Image and branch origins own source artifacts and perform `edit` steps. Prompt origins have no synthetic source; Step 1 performs `generate`, and later steps perform `edit` using the prior output. Each step persists its operation, prompt, and generation settings.

Exports preserve these rules through sequence projection. A prompt export begins at Step 1, a run-scoped branch export begins at Branch source, and a lineage-path branch export omits that copied duplicate.
