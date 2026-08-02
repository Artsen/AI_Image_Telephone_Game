import io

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
