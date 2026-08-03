from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from app.domain.models import ExportFrame, FitMode, FrameReference

from .storage import StorageService


@dataclass(frozen=True)
class RenderOptions:
    width: int
    height: int
    fit_mode: FitMode
    background_color: str
    include_frame_labels: bool
    include_branch_labels: bool
    include_prompt_captions: bool
    prompt_caption_max_characters: int
    include_phase_labels: bool = False


@dataclass(frozen=True)
class RenderResult:
    path: Path
    width: int
    height: int
    warnings: tuple[str, ...] = ()


class FrameRenderer:
    def __init__(self, storage: StorageService, configured_font: Path | None = None) -> None:
        self.storage = storage
        self.font_path = self._resolve_font(configured_font)

    @staticmethod
    def _resolve_font(configured: Path | None) -> Path | None:
        candidates = [
            configured,
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        ]
        return next((item.resolve() for item in candidates if item and item.is_file()), None)

    def render(
        self,
        frame: ExportFrame | FrameReference,
        storage_path: str,
        target: Path,
        options: RenderOptions,
    ) -> RenderResult:
        source = self.storage.resolve(storage_path)
        warnings: list[str] = []
        with Image.open(source) as opened:
            oriented = ImageOps.exif_transpose(opened)
            image = oriented.convert("RGBA")
        canvas = Image.new("RGB", (options.width, options.height), options.background_color)
        if options.fit_mode is FitMode.STRETCH:
            fitted = image.resize((options.width, options.height), Image.Resampling.LANCZOS)
        elif options.fit_mode is FitMode.COVER:
            fitted = ImageOps.fit(
                image,
                (options.width, options.height),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
        else:
            fitted = ImageOps.contain(
                image, (options.width, options.height), method=Image.Resampling.LANCZOS
            )
        left = (options.width - fitted.width) // 2
        top = (options.height - fitted.height) // 2
        canvas.paste(fitted.convert("RGB"), (left, top), fitted.getchannel("A"))
        image.close()
        fitted.close()

        draw = ImageDraw.Draw(canvas, "RGBA")
        font, font_warning = self._font(max(14, min(28, options.width // 48)))
        small_font, small_warning = self._font(max(12, min(22, options.width // 60)))
        if font_warning or small_warning:
            warnings.append("The configured font was unavailable; Pillow's fallback font was used.")
        margin = max(12, min(32, options.width // 40))
        top_lines: list[str] = []
        if options.include_frame_labels:
            top_lines.append(frame.label)
        if options.include_branch_labels and frame.branchBoundaryBefore:
            top_lines.append(frame.branchBoundaryLabel or "Branch boundary")
        if options.include_phase_labels and frame.phaseBoundaryBefore:
            phase_name = getattr(frame, "phaseName", None) or getattr(
                frame, "phaseNameSnapshot", None
            )
            if phase_name:
                top_lines.append(f"Phase: {phase_name}")
        if top_lines:
            text = "  |  ".join(top_lines)
            text = self._safe_text(text, font, warnings)
            box = draw.textbbox((0, 0), text, font=font)
            panel_width = min(options.width - margin * 2, box[2] - box[0] + 24)
            panel_height = box[3] - box[1] + 18
            draw.rounded_rectangle(
                (margin, margin, margin + panel_width, margin + panel_height),
                radius=4,
                fill=(8, 10, 12, 205),
            )
            draw.text((margin + 12, margin + 8), text, fill="white", font=font)

        prompt = frame.promptSnapshot if options.include_prompt_captions else None
        if prompt:
            prompt = prompt.strip()
            limit = options.prompt_caption_max_characters
            if len(prompt) > limit:
                prompt = f"{prompt[: max(1, limit - 3)].rstrip()}..."
            font_size = getattr(small_font, "size", 16)
            character_width = max(20, (options.width - margin * 2 - 24) // max(7, font_size // 2))
            lines = textwrap.wrap(prompt, width=character_width, break_long_words=True)[:4]
            if len(lines) == 4 and " ".join(lines) != prompt:
                lines[-1] = f"{lines[-1].rstrip('.')[: max(1, len(lines[-1]) - 3)]}..."
            caption = self._safe_text("\n".join(lines), small_font, warnings)
            box = draw.multiline_textbbox((0, 0), caption, font=small_font, spacing=4)
            panel_height = box[3] - box[1] + 24
            y = options.height - margin - panel_height
            draw.rounded_rectangle(
                (margin, y, options.width - margin, options.height - margin),
                radius=4,
                fill=(8, 10, 12, 215),
            )
            draw.multiline_text(
                (margin + 12, y + 12), caption, fill="white", font=small_font, spacing=4
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(target, format="PNG", optimize=False, compress_level=6)
        canvas.close()
        return RenderResult(target, options.width, options.height, tuple(dict.fromkeys(warnings)))

    def _font(self, size: int) -> tuple[ImageFont.ImageFont, bool]:
        if self.font_path:
            try:
                return ImageFont.truetype(str(self.font_path), size), False
            except OSError:
                pass
        return ImageFont.load_default(size=size), True

    @staticmethod
    def _safe_text(text: str, font: ImageFont.ImageFont, warnings: list[str]) -> str:
        try:
            font.getmask(text)
            return text
        except (UnicodeEncodeError, OSError):
            warnings.append(
                "Some caption glyphs were replaced because the fallback font lacks them."
            )
            return text.encode("ascii", "replace").decode("ascii")
