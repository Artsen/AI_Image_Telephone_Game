from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.domain.models import (
    AnimatedWebpExportSettings,
    ContactSheetExportSettings,
    ExportFrame,
    GifExportSettings,
    Mp4ExportSettings,
    SequenceZipExportSettings,
)

from .errors import public_error
from .ffmpeg import FfmpegRuntime

CancelCheck = Callable[[], bool]
ProgressCallback = Callable[[int, str], None]
MANIFEST_SCHEMA_VERSION = "image-telephone-sequence-v1"


@dataclass(frozen=True)
class EncodeResult:
    path: Path
    media_type: str
    width: int | None
    height: int | None
    duration_ms: int | None
    frame_count: int
    codec: str | None


def safe_output_name(value: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-._")[:80]
    return safe or "image-telephone-export"


def frame_durations(frame_count: int, base: int, first_hold: int, last_hold: int) -> list[int]:
    durations = [base for _ in range(frame_count)]
    if durations:
        durations[0] += first_hold
        durations[-1] += last_hold
    return durations


def _open_frames(paths: list[Path]) -> list[Image.Image]:
    frames: list[Image.Image] = []
    try:
        for path in paths:
            with Image.open(path) as image:
                frames.append(image.convert("RGB"))
        return frames
    except Exception:
        for frame in frames:
            frame.close()
        raise


def encode_gif(
    paths: list[Path],
    output: Path,
    settings: GifExportSettings,
    durations: list[int],
    canceled: CancelCheck,
) -> EncodeResult:
    if canceled():
        raise InterruptedError("Export canceled before GIF encoding.")
    frames = _open_frames(paths)
    try:
        representative = Image.new("RGB", (256, max(1, len(frames)) * 64))
        for index, frame in enumerate(frames):
            sample = frame.copy()
            sample.thumbnail((256, 64), Image.Resampling.LANCZOS)
            representative.paste(sample, (0, index * 64))
            sample.close()
        palette = representative.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        representative.close()
        dither = Image.Dither.FLOYDSTEINBERG if settings.dithering else Image.Dither.NONE
        indexed = [frame.quantize(palette=palette, dither=dither) for frame in frames]
        indexed[0].save(
            output,
            format="GIF",
            save_all=True,
            append_images=indexed[1:],
            duration=durations,
            loop=settings.loopCount,
            optimize=settings.optimizeColors,
            disposal=2,
        )
        for frame in indexed:
            frame.close()
    finally:
        for frame in frames:
            frame.close()
    if canceled():
        output.unlink(missing_ok=True)
        raise InterruptedError("Export canceled during GIF encoding.")
    with Image.open(output) as result:
        if not result.is_animated or result.n_frames != len(paths):
            raise OSError("The GIF encoder did not produce every selected frame.")
        width, height = result.size
    return EncodeResult(output, "image/gif", width, height, sum(durations), len(paths), "gif")


def encode_animated_webp(
    paths: list[Path],
    output: Path,
    settings: AnimatedWebpExportSettings,
    durations: list[int],
    canceled: CancelCheck,
) -> EncodeResult:
    if canceled():
        raise InterruptedError("Export canceled before animated WebP encoding.")
    frames = _open_frames(paths)
    methods = {"fast": 2, "balanced": 4, "best": 6}
    try:
        frames[0].save(
            output,
            format="WEBP",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=settings.loopCount,
            quality=settings.quality,
            lossless=settings.lossless,
            method=methods[settings.effort],
        )
    finally:
        for frame in frames:
            frame.close()
    if canceled():
        output.unlink(missing_ok=True)
        raise InterruptedError("Export canceled during animated WebP encoding.")
    with Image.open(output) as result:
        if not result.is_animated or result.n_frames != len(paths):
            raise OSError("The WebP encoder produced a static or incomplete image.")
        width, height = result.size
    return EncodeResult(
        output, "image/webp", width, height, sum(durations), len(paths), "animated-webp"
    )


def encode_contact_sheet(
    paths: list[Path],
    output: Path,
    settings: ContactSheetExportSettings,
    title: str,
    canceled: CancelCheck,
    progress: ProgressCallback,
) -> EncodeResult:
    with Image.open(paths[0]) as first:
        cell_width, cell_height = first.size
    columns = min(settings.columns, len(paths))
    rows = (len(paths) + columns - 1) // columns
    header_height = 72 if settings.header else 0
    width = columns * cell_width + (columns + 1) * settings.padding
    height = rows * cell_height + (rows + 1) * settings.padding + header_height
    if width > 16_384 or height > 16_384 or width * height > 100_000_000:
        raise public_error("export_limit", "The requested contact sheet is too large.")
    sheet = Image.new("RGB", (width, height), settings.backgroundColor)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    if settings.header:
        draw.text(
            (settings.padding, settings.padding),
            f"{title}  |  {len(paths)} frames  |  {settings.sequenceScope.value}",
            fill="white",
            font=font,
        )
    try:
        for index, path in enumerate(paths):
            if canceled():
                raise InterruptedError("Export canceled while assembling the contact sheet.")
            with Image.open(path) as frame:
                x = settings.padding + (index % columns) * (cell_width + settings.padding)
                y = (
                    header_height
                    + settings.padding
                    + (index // columns) * (cell_height + settings.padding)
                )
                sheet.paste(frame.convert("RGB"), (x, y))
            progress(round(((index + 1) / len(paths)) * 100), "Assembling contact sheet.")
        if settings.outputFormat == "jpeg":
            sheet.save(output, format="JPEG", quality=90, optimize=True)
            media_type = "image/jpeg"
        else:
            sheet.save(output, format="PNG", optimize=False, compress_level=6)
            media_type = "image/png"
    finally:
        sheet.close()
    with Image.open(output) as result:
        actual_width, actual_height = result.size
    return EncodeResult(
        output,
        media_type,
        actual_width,
        actual_height,
        None,
        len(paths),
        settings.outputFormat,
    )


def encode_sequence_zip(
    output: Path,
    settings: SequenceZipExportSettings,
    frames: list[ExportFrame],
    source_paths: list[Path],
    rendered_paths: list[Path],
    export_id: str,
    source_name: str,
    created_at: str,
    canceled: CancelCheck,
    progress: ProgressCallback,
    telemetry: dict | None = None,
    contact_sheet: Path | None = None,
) -> EncodeResult:
    selected = source_paths if settings.frameMode == "original" else rendered_paths
    manifest_frames: list[dict[str, object]] = []
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for index, (frame, path) in enumerate(zip(frames, selected, strict=True)):
            if canceled():
                raise InterruptedError("Export canceled while assembling the ZIP package.")
            extension = path.suffix.lower() if settings.frameMode == "original" else ".png"
            role = "source" if frame.kind == "source" else f"step-{frame.stepIndex or index}"
            file_name = f"{index:03d}-{role}{extension}"
            archive.write(path, arcname=file_name)
            manifest_frames.append(
                {
                    "ordinal": frame.ordinal,
                    "fileName": file_name,
                    "artifactIdSnapshot": frame.artifactIdSnapshot,
                    "runIdSnapshot": frame.runIdSnapshot,
                    "runNameSnapshot": frame.runNameSnapshot,
                    "stepIndex": frame.stepIndex,
                    "label": frame.label,
                    "kind": frame.kind,
                    "operation": frame.operation.value if frame.operation else None,
                    "promptSnapshot": frame.promptSnapshot
                    if settings.includePromptCaptions
                    else None,
                    "originalWidth": frame.width,
                    "originalHeight": frame.height,
                    "mediaType": frame.mediaType,
                    "branchBoundaryBefore": frame.branchBoundaryBefore,
                    "branchBoundaryLabel": frame.branchBoundaryLabel,
                    "createdAt": frame.createdAt,
                }
            )
            progress(round(((index + 1) / len(selected)) * 80), "Adding ordered frames.")
        manifest = {
            "schemaVersion": MANIFEST_SCHEMA_VERSION,
            "exportId": export_id,
            "createdAt": created_at,
            "sequenceScope": settings.sequenceScope.value,
            "lineageId": frames[0].lineageId,
            "sourceRunSnapshot": source_name,
            "frameCount": len(frames),
            "settings": settings.model_dump(mode="json"),
            "branchBoundaries": [
                {
                    "beforeOrdinal": frame.ordinal,
                    "label": frame.branchBoundaryLabel,
                }
                for frame in frames
                if frame.branchBoundaryBefore
            ],
            "frames": manifest_frames,
        }
        if settings.includeJsonManifest:
            archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        if settings.includeCsvManifest:
            buffer = io.StringIO(newline="")
            fieldnames = list(manifest_frames[0])
            writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(manifest_frames)
            archive.writestr("manifest.csv", buffer.getvalue())
        if settings.includeTelemetrySummary and telemetry is not None:
            archive.writestr("telemetry-summary.json", json.dumps(telemetry, indent=2))
        if settings.includeContactSheet and contact_sheet and contact_sheet.exists():
            archive.write(contact_sheet, arcname="contact-sheet.png")
    return EncodeResult(output, "application/zip", None, None, None, len(frames), "zip")


def _concat_manifest(paths: list[Path], durations: list[int], target: Path) -> None:
    lines: list[str] = ["ffconcat version 1.0"]
    for path, duration in zip(paths, durations, strict=True):
        escaped = path.resolve().as_posix().replace("'", "'\\''")
        lines.extend((f"file '{escaped}'", f"duration {duration / 1000:.6f}"))
    last = paths[-1].resolve().as_posix().replace("'", "'\\''")
    lines.append(f"file '{last}'")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def encode_mp4(
    paths: list[Path],
    output: Path,
    settings: Mp4ExportSettings,
    durations: list[int],
    runtime: FfmpegRuntime,
    canceled: CancelCheck,
    progress: ProgressCallback,
    timeout_seconds: int = 600,
) -> EncodeResult:
    if not runtime.mp4_available or not runtime.executable or not runtime.h264_encoder:
        raise public_error("capability_unavailable", "MP4 export is unavailable on this system.")
    manifest = output.parent / "frames.ffconcat"
    _concat_manifest(paths, durations, manifest)
    quality = {
        "high": (18, "slow"),
        "balanced": (23, "medium"),
        "small": (28, "fast"),
    }[settings.qualityPreset]
    args = [
        str(runtime.executable),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(manifest),
        "-fps_mode",
        "vfr",
        "-c:v",
        runtime.h264_encoder,
        "-crf",
        str(quality[0]),
        "-preset",
        quality[1],
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-movflags",
        "+faststart",
        "-progress",
        "pipe:1",
        "-nostats",
        str(output),
    ]
    diagnostic = output.parent / "ffmpeg-diagnostic.log"
    started = time.monotonic()
    with diagnostic.open("w+", encoding="utf-8") as errors:
        process = subprocess.Popen(
            args,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            cwd=output.parent,
            env={**os.environ, "AV_LOG_FORCE_NOCOLOR": "1"},
        )
        assert process.stdout is not None
        total_us = max(1, sum(durations) * 1000)
        while True:
            if canceled():
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
                output.unlink(missing_ok=True)
                raise InterruptedError("Export canceled during MP4 encoding.")
            if time.monotonic() - started > timeout_seconds:
                process.kill()
                process.wait(timeout=3)
                raise TimeoutError("FFmpeg exceeded the export time limit.")
            line = process.stdout.readline()
            if line:
                key, _, value = line.strip().partition("=")
                if key in {"out_time_us", "out_time_ms"} and value.isdigit():
                    encoded = int(value)
                    progress(min(99, round((encoded / total_us) * 100)), "Encoding MP4 video.")
            elif process.poll() is not None:
                break
            else:
                time.sleep(0.02)
        if process.returncode != 0:
            errors.seek(0)
            excerpt = errors.read()[-2000:]
            raise OSError(f"FFmpeg failed: {excerpt}")
    return validate_mp4(output, runtime, len(paths), sum(durations))


def validate_mp4(
    output: Path, runtime: FfmpegRuntime, frame_count: int, requested_duration_ms: int
) -> EncodeResult:
    if not output.is_file() or output.stat().st_size == 0:
        raise OSError("FFmpeg did not create a nonempty MP4 file.")
    if runtime.ffprobe:
        completed = subprocess.run(
            [
                str(runtime.ffprobe),
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(output),
            ],
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if completed.returncode != 0:
            raise OSError("FFprobe could not validate the MP4 output.")
        payload = json.loads(completed.stdout)
        streams = payload.get("streams", [])
        videos = [stream for stream in streams if stream.get("codec_type") == "video"]
        audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
        if len(videos) != 1 or audios:
            raise OSError("The MP4 output does not contain exactly one video stream and no audio.")
        video = videos[0]
        duration = float(payload.get("format", {}).get("duration", 0))
        return EncodeResult(
            output,
            "video/mp4",
            int(video["width"]),
            int(video["height"]),
            round(duration * 1000) if duration else requested_duration_ms,
            frame_count,
            str(video.get("codec_name") or "h264"),
        )
    completed = subprocess.run(
        [str(runtime.executable), "-v", "error", "-i", str(output), "-f", "null", "-"],
        shell=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if completed.returncode != 0:
        raise OSError("FFmpeg could not validate the MP4 output.")
    return EncodeResult(
        output,
        "video/mp4",
        None,
        None,
        requested_duration_ms,
        frame_count,
        "h264",
    )
