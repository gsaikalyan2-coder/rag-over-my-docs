"""Shared setup for the ingestion tests."""

from pathlib import Path

import pytest

from rag import config


@pytest.fixture(autouse=True)
def temporary_data_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point every data path in config to a temporary folder, for every test."""
    real_data_dir = config.DATA_DIR
    temporary_dir = tmp_path / "data"
    temporary_dir.mkdir()
    for name, value in list(vars(config).items()):
        if isinstance(value, Path) and value.is_relative_to(real_data_dir):
            new_path = temporary_dir / value.relative_to(real_data_dir)
            monkeypatch.setattr(config, name, new_path)
    return temporary_dir
