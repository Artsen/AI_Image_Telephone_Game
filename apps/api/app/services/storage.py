from __future__ import annotations

import io
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .errors import public_error

MEDIA_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}


@dataclass(frozen=True)
class StoredImage:
    artifact_id: str
    relative_path: str
    media_type: str
    size_bytes: int
    width: int
    height: int


class StorageService:
    def __init__(self, root: Path, max_upload_bytes: int = 20 * 1024 * 1024) -> None:
        self.root = root.resolve()
        self.max_upload_bytes = max_upload_bytes
        for directory in (
            "sources",
            "generated",
            "candidates",
            "exports",
            "temporary",
            "temporary/exports",
            "temporary/export-deletions",
        ):
            (self.root / directory).mkdir(parents=True, exist_ok=True)

    def resolve(self, relative_path: str) -> Path:
        candidate = (self.root / relative_path).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise public_error("storage_failure", "The requested artifact path is invalid.")
        return candidate

    def writable(self) -> bool:
        probe = self.resolve("temporary/.ready")
        try:
            probe.write_text("ready", encoding="ascii")
            probe.unlink()
            return True
        except OSError:
            return False

    def store_upload(self, stream: object, media_type: str) -> StoredImage:
        if media_type not in MEDIA_TYPES:
            raise public_error("unsupported_image", "Upload a PNG, JPEG, or WebP image.")
        data = stream.read(self.max_upload_bytes + 1)  # type: ignore[attr-defined]
        if len(data) > self.max_upload_bytes:
            raise public_error("validation_error", "The image exceeds the 20 MB upload limit.")
        return self._store_bytes(data, "sources", media_type)

    def store_generated(self, data: bytes, media_type: str = "image/png") -> StoredImage:
        detected = self.detect_media_type(data)
        if detected != media_type:
            raise public_error(
                "provider_service", "The provider returned a different image format than requested."
            )
        return self._store_bytes(data, "generated", detected)

    def store_candidate(self, data: bytes, media_type: str = "image/png") -> StoredImage:
        detected = self.detect_media_type(data)
        if detected != media_type:
            raise public_error(
                "provider_service", "The provider returned a different image format than requested."
            )
        return self._store_bytes(data, "candidates", detected)

    @staticmethod
    def detect_media_type(data: bytes) -> str:
        try:
            with Image.open(io.BytesIO(data)) as image:
                image_format = (image.format or "").upper()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
            raise public_error(
                "unsupported_image", "The generated file is not a valid image."
            ) from error
        detected = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}.get(
            image_format
        )
        if detected is None:
            raise public_error("unsupported_image", "The generated image format is unsupported.")
        return detected

    def copy_as_source(self, source_path: str, media_type: str) -> StoredImage:
        """Create an independently owned source artifact inside managed storage."""
        source = self.resolve(source_path)
        try:
            return self._store_bytes(source.read_bytes(), "sources", media_type)
        except OSError as error:
            raise public_error(
                "storage_failure", "The branch source could not be copied."
            ) from error

    def _store_bytes(self, data: bytes, directory: str, media_type: str) -> StoredImage:
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
            raise public_error(
                "unsupported_image", "The uploaded file is not a valid image."
            ) from error
        artifact_id = uuid.uuid4().hex
        relative_path = f"{directory}/{artifact_id}{MEDIA_TYPES[media_type]}"
        try:
            self.resolve(relative_path).write_bytes(data)
        except OSError as error:
            raise public_error(
                "storage_failure", "The image could not be stored locally."
            ) from error
        return StoredImage(artifact_id, relative_path, media_type, len(data), width, height)

    def copy_as_mock_output(self, source_path: str) -> StoredImage:
        source = self.resolve(source_path)
        target_id = uuid.uuid4().hex
        target = self.resolve(f"generated/{target_id}{source.suffix.lower()}")
        shutil.copyfile(source, target)
        media_type = next(
            (key for key, value in MEDIA_TYPES.items() if value == source.suffix.lower()),
            "image/png",
        )
        return self.store_generated(target.read_bytes(), media_type)

    def stage_run_deletion(self, run_id: str, relative_paths: list[str]) -> list[tuple[Path, Path]]:
        quarantine = self.resolve(f"temporary/deletions/{run_id}")
        quarantine.mkdir(parents=True, exist_ok=True)
        staged: list[tuple[Path, Path]] = []
        try:
            for relative_path in relative_paths:
                source = self.resolve(relative_path)
                if not source.exists():
                    continue
                target = quarantine / source.name
                self._replace_with_retry(source, target)
                staged.append((source, target))
        except OSError as error:
            self.restore_staged(staged)
            raise public_error(
                "storage_failure", "The run files could not be prepared for deletion."
            ) from error
        return staged

    def _replace_with_retry(self, source: Path, target: Path) -> None:
        for attempt in range(8):
            try:
                os.replace(source, target)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))

    def restore_staged(self, staged: list[tuple[Path, Path]]) -> None:
        for original, quarantined in reversed(staged):
            if quarantined.exists():
                original.parent.mkdir(parents=True, exist_ok=True)
                os.replace(quarantined, original)

    def finalize_staged(self, run_id: str) -> bool:
        quarantine = self.resolve(f"temporary/deletions/{run_id}")
        try:
            if quarantine.exists():
                shutil.rmtree(quarantine)
            return True
        except OSError:
            return False

    def prepare_export(self, export_id: str) -> Path:
        target = self.resolve(f"temporary/exports/{export_id}")
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        return target

    def finalize_export(self, export_id: str, source: Path, file_name: str) -> str:
        if source.parent.resolve() != self.resolve(f"temporary/exports/{export_id}"):
            raise public_error("storage_failure", "The temporary export path is invalid.")
        target_dir = self.resolve(f"exports/{export_id}")
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / file_name
        try:
            os.replace(source, target)
        except OSError as error:
            raise public_error(
                "storage_failure", "The completed export could not be stored."
            ) from error
        return target.relative_to(self.root).as_posix()

    def cleanup_export_temporary(self, export_id: str) -> bool:
        directory = self.resolve(f"temporary/exports/{export_id}")
        try:
            if directory.exists():
                shutil.rmtree(directory)
            return True
        except OSError:
            return False

    def cleanup_abandoned_exports(self, minimum_age_seconds: int = 3600) -> int:
        root = self.resolve("temporary/exports")
        cutoff = time.time() - minimum_age_seconds
        removed = 0
        for child in root.iterdir():
            try:
                if child.is_dir() and child.stat().st_mtime < cutoff:
                    shutil.rmtree(child)
                    removed += 1
            except OSError:
                continue
        return removed

    def stage_export_deletion(
        self, export_id: str, relative_path: str | None
    ) -> list[tuple[Path, Path]]:
        if not relative_path:
            return []
        source = self.resolve(relative_path)
        if not source.exists():
            return []
        quarantine = self.resolve(f"temporary/export-deletions/{export_id}")
        quarantine.mkdir(parents=True, exist_ok=True)
        target = quarantine / source.name
        try:
            self._replace_with_retry(source, target)
            return [(source, target)]
        except OSError as error:
            raise public_error(
                "storage_failure", "The export file could not be prepared for deletion."
            ) from error

    def finalize_export_deletion(self, export_id: str) -> bool:
        quarantine = self.resolve(f"temporary/export-deletions/{export_id}")
        export_dir = self.resolve(f"exports/{export_id}")
        try:
            if quarantine.exists():
                shutil.rmtree(quarantine)
            if export_dir.exists():
                shutil.rmtree(export_dir)
            return True
        except OSError:
            return False
