# Media and sequence exports

Image Telephone 2.3 turns an immutable run or lineage-path sequence into local media. Export work never reads an OpenAI key, calls a provider, records provider usage, or creates provider cost.

## Formats

| Format        | Encoder          | Notes                                                             |
| ------------- | ---------------- | ----------------------------------------------------------------- |
| MP4           | FFmpeg `libx264` | H.264, `yuv420p`, variable timing, no audio, fast start           |
| GIF           | Pillow           | Global deterministic palette; limited color and potentially large |
| Animated WebP | Pillow           | Offered only after a real two-frame runtime encode/decode probe   |
| Contact sheet | Pillow           | PNG or JPEG grid with two to eight columns                        |
| Sequence ZIP  | `zipfile`        | Original bytes or normalized PNGs plus JSON/CSV manifests         |

FFmpeg is optional. Its absence disables only MP4. No executable is bundled or downloaded.

## Sequence and timing

Exports call `LineageService.sequence` and persist the selected continuous range in `export_frames` before queueing. They never reconstruct order from database rows. Prompt roots begin at Step 1. Image roots can begin at Source. A branch run begins at Branch source; a lineage-path export omits the copied duplicate and records the boundary before the first child frame.

Frame indices are zero-based and inclusive. Animations need at least two frames; contact sheets and ZIP packages need one. At most 51 frames can be selected.

The first and last holds are additional to the base duration. For three frames at 500 ms with 1,000 ms and 2,000 ms holds, durations are 1,500, 500, and 2,500 ms. Animation duration is capped at 300 seconds.

## Rendering

The shared renderer applies EXIF orientation, decodes PNG/JPEG/WebP, converts to an opaque RGB canvas, and saves deterministic intermediate PNGs. `contain` preserves the whole frame with background fill, `cover` center-crops, and `stretch` fills while permitting aspect-ratio changes. MP4 dimensions must be even; source-maximum MP4 dimensions are normalized downward by at most one pixel.

Optional frame labels, branch labels, and wrapped prompt excerpts use the immutable snapshots. Font resolution is `IMAGE_TELEPHONE_EXPORT_FONT_PATH`, a common system font, then Pillow fallback. Missing glyphs produce a warning rather than failing the export.

## Lifecycle

Creation snapshots frames and settings, creates an export record and generic `mediaExport` local job, then queues the dedicated bounded executor. Stages are queued, snapshotting, rendering frames, encoding, validating, finalizing, and completed. Poll `/api/local-jobs/{id}` or reopen Exports after refresh.

Cancellation is persistent and checked between frames and ZIP/contact-sheet items. FFmpeg is terminated and then killed only if needed. Pillow animation calls cannot be interrupted internally; a result is discarded if cancellation arrived during encoding. Retry reuses the saved frame snapshot and fails if its source artifacts were deleted.

Completed exports live independently under `data/exports`. Source-run deletion preserves them and nulls the live source link; active exports block deletion. Export deletion stages the managed file, commits database deletion, then removes the quarantine. Startup marks queued/running exports interrupted, removes abandoned temporary data, preserves completed outputs, and never auto-restarts local work.

## Limits and security

The server bounds frame count, dimensions, pixel counts, duration, output bytes, worker count, disk needs, and subprocess time. FFmpeg uses an argument list, `shell=False`, `-nostdin`, machine-readable progress, a controlled working directory, and generated paths. API callers cannot provide executable paths, codecs, command options, or ZIP paths. Absolute paths, keys, authorization values, raw provider responses, and the SQLite file never enter public contracts or manifests.

Configuration:

- `IMAGE_TELEPHONE_EXPORT_WORKERS=1`
- `IMAGE_TELEPHONE_MAX_EXPORT_BYTES=536870912`
- `IMAGE_TELEPHONE_MAX_EXPORT_DURATION_SECONDS=300`
- `IMAGE_TELEPHONE_EXPORT_FONT_PATH`
- `IMAGE_TELEPHONE_FFMPEG_PATH`

FFmpeg and Pillow documentation was verified on 2026-08-03.

Primary references: [FFmpeg](https://ffmpeg.org/ffmpeg.html),
[ffprobe](https://ffmpeg.org/ffprobe.html), and
[Pillow image formats](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html).
