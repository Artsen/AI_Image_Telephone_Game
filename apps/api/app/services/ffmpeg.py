from __future__ import annotations

import io
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from app.domain.models import ExportCapabilities, ExportFormat, ExportFormatCapability

DOCUMENTATION_VERIFIED_AT = "2026-08-03"
MAX_FRAMES = 51
MAX_DURATION_MS = 300_000
FORMAT_LIMITS: dict[ExportFormat, tuple[int, int | None]] = {
    ExportFormat.MP4: (3840 * 2160, MAX_DURATION_MS),
    ExportFormat.GIF: (1920 * 1080, MAX_DURATION_MS),
    ExportFormat.ANIMATED_WEBP: (2560 * 1440, MAX_DURATION_MS),
    ExportFormat.CONTACT_SHEET: (100_000_000, None),
    ExportFormat.SEQUENCE_ZIP: (3840 * 2160, None),
}


@dataclass(frozen=True)
class FfmpegRuntime:
    executable: Path | None
    ffprobe: Path | None
    version_summary: str | None
    h264_encoder: str | None
    mp4_muxer: bool
    warning: str | None = None

    @property
    def mp4_available(self) -> bool:
        return bool(self.executable and self.mp4_muxer and self.h264_encoder)


def _run(executable: Path, *arguments: str, timeout: int = 8) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(executable), *arguments],
        shell=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def detect_ffmpeg(configured_path: Path | None = None) -> FfmpegRuntime:
    candidate: Path | None
    if configured_path is not None:
        candidate = configured_path.expanduser().resolve()
        if not candidate.is_file():
            return FfmpegRuntime(
                None,
                None,
                None,
                None,
                False,
                "The configured FFmpeg executable is not a regular file.",
            )
    else:
        found = shutil.which("ffmpeg")
        candidate = Path(found).resolve() if found else None
    if candidate is None:
        return FfmpegRuntime(
            None,
            None,
            None,
            None,
            False,
            "MP4 export requires a local FFmpeg build with libx264.",
        )
    try:
        version = _run(candidate, "-version")
        if version.returncode != 0:
            raise OSError("version command failed")
        first_line = (version.stdout or version.stderr).splitlines()[0][:160]
        muxers = _run(candidate, "-hide_banner", "-muxers")
        encoders = _run(candidate, "-hide_banner", "-encoders")
    except (OSError, subprocess.SubprocessError, IndexError):
        return FfmpegRuntime(
            None, None, None, None, False, "The detected FFmpeg executable could not be validated."
        )
    mp4_muxer = muxers.returncode == 0 and any(
        line.strip().endswith(" mp4             MP4 (MPEG-4 Part 14)")
        or line.lstrip().startswith("E  mp4 ")
        for line in muxers.stdout.splitlines()
    )
    encoder = "libx264" if encoders.returncode == 0 and "libx264" in encoders.stdout else None
    probe_candidate: Path | None = None
    adjacent = candidate.with_name(
        "ffprobe.exe" if candidate.suffix.lower() == ".exe" else "ffprobe"
    )
    if adjacent.is_file():
        probe_candidate = adjacent
    elif found_probe := shutil.which("ffprobe"):
        probe_candidate = Path(found_probe).resolve()
    if probe_candidate:
        try:
            if _run(probe_candidate, "-version").returncode != 0:
                probe_candidate = None
        except (OSError, subprocess.SubprocessError):
            probe_candidate = None
    warning = None
    if not mp4_muxer:
        warning = "The detected FFmpeg build does not provide the MP4 muxer."
    elif encoder is None:
        warning = "The detected FFmpeg build does not provide the required libx264 encoder."
    return FfmpegRuntime(candidate, probe_candidate, first_line, encoder, mp4_muxer, warning)


def detect_animated_webp() -> bool:
    """Exercise the installed encoder and decoder instead of trusting a version flag."""
    target = io.BytesIO()
    frames = [Image.new("RGB", (2, 2), color) for color in ("#ff0000", "#0000ff")]
    try:
        frames[0].save(
            target,
            format="WEBP",
            save_all=True,
            append_images=frames[1:],
            duration=[100, 100],
            loop=0,
        )
        target.seek(0)
        with Image.open(target) as result:
            return bool(getattr(result, "is_animated", False) and result.n_frames == 2)
    except (OSError, ValueError):
        return False
    finally:
        for frame in frames:
            frame.close()


class ExportCapabilityService:
    def __init__(self, configured_path: Path | None = None) -> None:
        self.ffmpeg = detect_ffmpeg(configured_path)
        self.animated_webp = detect_animated_webp()

    def public(self) -> ExportCapabilities:
        formats: list[ExportFormatCapability] = []
        for export_format in ExportFormat:
            available = True
            reason = None
            if export_format is ExportFormat.MP4 and not self.ffmpeg.mp4_available:
                available = False
                reason = self.ffmpeg.warning
            if export_format is ExportFormat.ANIMATED_WEBP and not self.animated_webp:
                available = False
                reason = "This Pillow build cannot encode and decode animated WebP files."
            pixels, duration = FORMAT_LIMITS[export_format]
            formats.append(
                ExportFormatCapability(
                    format=export_format,
                    available=available,
                    reason=reason,
                    maxFrames=MAX_FRAMES,
                    maxPixelCount=pixels,
                    maxDurationMs=duration,
                )
            )
        supported = [item.format for item in formats if item.available]
        warnings = [item.reason for item in formats if item.reason]
        return ExportCapabilities(
            supportedFormats=supported,
            formats=formats,
            mp4Available=self.ffmpeg.mp4_available,
            animatedWebpAvailable=self.animated_webp,
            ffmpegVersion=self.ffmpeg.version_summary,
            h264Encoder=self.ffmpeg.h264_encoder,
            ffprobeAvailable=self.ffmpeg.ffprobe is not None,
            pillowAnimatedWebpSupport=self.animated_webp,
            presets={
                "720pLandscape": [1280, 720],
                "1080pLandscape": [1920, 1080],
                "1080pPortrait": [1080, 1920],
                "square": [1080, 1080],
            },
            warnings=[warning for warning in warnings if warning],
            documentationVerifiedAt=DOCUMENTATION_VERIFIED_AT,
        )
