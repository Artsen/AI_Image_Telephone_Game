# Export manifest schema

Sequence ZIP exports use `image-telephone-sequence-v1`. `manifest.json` contains:

| Field               | Meaning                                   |
| ------------------- | ----------------------------------------- |
| `schemaVersion`     | `image-telephone-sequence-v1`             |
| `exportId`          | Stable export identifier                  |
| `createdAt`         | UTC export creation timestamp             |
| `sequenceScope`     | `run` or `lineagePath`                    |
| `lineageId`         | Stable experiment lineage                 |
| `sourceRunSnapshot` | Source run name captured at creation      |
| `frameCount`        | Number of ordered selected frames         |
| `settings`          | Validated format-specific export settings |
| `branchBoundaries`  | Boundary ordinal and child-run label      |
| `frames`            | Ordered frame records                     |

Each frame records `ordinal`, safe `fileName`, artifact/run/name snapshots, step index, label, kind, operation, optional prompt snapshot, original dimensions, media type, branch boundary metadata, and creation timestamp. Prompt snapshots appear only when prompt captions were requested.

`manifest.csv` uses the same one-row-per-frame fields with standard CSV escaping. Optional `telemetry-summary.json` contains local-processing context and zero provider cost. Optional `contact-sheet.png` uses the same normalized frames.

Frame filenames use a numeric prefix and generated role, for example `000-source.png` and `001-step-1.webp`. Run names and prompts never become archive paths. Manifests exclude absolute paths, API keys, authorization data, raw provider responses, databases, and internal storage locations.
