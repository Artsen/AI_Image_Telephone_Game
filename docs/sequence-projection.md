# Sequence projection

`LineageService.sequence(runId, scope)` is the ordering boundary for Compare, drift analysis, and exports. `run` returns the local source when present plus successful generated frames. `lineagePath` walks the selected ancestry, truncates each parent at the chosen branch frame, omits copied branch-source duplicates, and emits boundary metadata.

Frame references include immutable display metadata, operation, prompt snapshot, origin, media type, dimensions, and public artifact URL. Missing ancestors return the earliest recoverable sequence with `complete: false` and warnings. Export creation persists a selected continuous zero-based range from this result and never reprojects during execution or retry.
