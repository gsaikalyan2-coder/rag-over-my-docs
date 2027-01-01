"""Shared setup for the ingestion tests."""

import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytesseract
import pytest

from rag import config
from rag.ingestion import embedder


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


@pytest.fixture(autouse=True)
def no_real_tesseract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that would start the real Tesseract."""

    def fail(*args: object, **options: object) -> None:
        pytest.fail("A test tried to run the real Tesseract")

    monkeypatch.setattr(pytesseract, "image_to_data", fail)


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail any test that would load the real embedding model."""

    def fail(*args: object, **options: object) -> None:
        pytest.fail("A test tried to load the real embedding model")

    library = SimpleNamespace(SentenceTransformer=fail)
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)
    embedder.load_model.cache_clear()
    yield
    embedder.load_model.cache_clear()
