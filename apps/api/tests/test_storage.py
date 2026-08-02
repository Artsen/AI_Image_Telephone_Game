import io
import os

import pytest
from conftest import image_bytes

from app.services.errors import AppError
from app.services.storage import StorageService


def test_storage_rejects_path_traversal(data_dir) -> None:
    storage = StorageService(data_dir)
    with pytest.raises(AppError, match="invalid"):
        storage.resolve("../../outside.png")


def test_storage_uses_generated_names(data_dir) -> None:
    storage = StorageService(data_dir)
    result = storage.store_upload(io.BytesIO(image_bytes()), "image/png")
    assert result.relative_path.startswith("sources/")
    assert "sample" not in result.relative_path


def test_deletion_retries_transient_windows_file_locks(data_dir, monkeypatch) -> None:
    storage = StorageService(data_dir)
    stored = storage.store_upload(io.BytesIO(image_bytes()), "image/png")
    attempts = 0
    replace = os.replace

    def flaky_replace(source, target):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("file is temporarily in use")
        replace(source, target)

    monkeypatch.setattr("app.services.storage.os.replace", flaky_replace)
    staged = storage.stage_run_deletion("run-id", [stored.relative_path])
    assert attempts == 3
    assert len(staged) == 1
