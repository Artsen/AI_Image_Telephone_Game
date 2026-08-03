# FFmpeg setup

FFmpeg is optional and used only for MP4 export. GIF, animated WebP, contact sheets, ZIP packages, generation, comparison, and drift analysis do not require it. Image Telephone does not bundle or download an executable.

## Detection

The backend checks `IMAGE_TELEPHONE_FFMPEG_PATH`, then the operating-system `PATH`. A configured value must resolve to a regular file and pass `ffmpeg -version`. The capability probe also requires the MP4 muxer and `libx264`. `ffprobe` is detected beside FFmpeg and then on `PATH`; it validates stream count, codec, dimensions, duration, and the absence of audio.

The public capability response includes only a safe version line, encoder name, availability, and guidance. It never includes an absolute path. Missing optional support does not fail `/ready`.

## Installation

Windows: install a trusted FFmpeg build with `libx264`, add its `bin` directory to `PATH`, or set `IMAGE_TELEPHONE_FFMPEG_PATH` to `ffmpeg.exe`.

macOS: install FFmpeg through a trusted package manager and confirm `ffmpeg -encoders` lists `libx264`.

Linux: install the distribution package that includes the MP4 muxer and `libx264`; minimal builds may omit the encoder.

Verify:

```powershell
ffmpeg -version
ffmpeg -hide_banner -muxers
ffmpeg -hide_banner -encoders
ffprobe -version
```

Restart the API after changing environment variables. `GET /api/export-capabilities` reports the active result.

Command choices were verified against the official FFmpeg and ffprobe documentation on 2026-08-03. MP4 input uses an ffconcat manifest for per-frame durations and `-fps_mode vfr`, the current replacement for deprecated `-vsync` timing usage.

Primary references: [FFmpeg documentation](https://ffmpeg.org/ffmpeg.html) and
[ffprobe documentation](https://ffmpeg.org/ffprobe.html).
