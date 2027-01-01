"""Tests for the manifest file, the settings fingerprint and the index version."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from rag import config
from rag.ingestion import manifest
from rag.ingestion.manifest import ManifestEntry

ENTRY = ManifestEntry("sub/அ.pdf", "அ.pdf", "hash-a", "settings", finished=True)
OTHER = ManifestEntry("b.md", "b.md", "hash-b", "settings", finished=False)


def test_entries_read_back_exactly_equal() -> None:
    manifest.save_manifest([ENTRY, OTHER])
    assert manifest.load_manifest() == {"அ.pdf": ENTRY, "b.md": OTHER}


def test_missing_manifest_has_no_entries() -> None:
    assert manifest.load_manifest() == {}


def test_an_entry_replaces_the_one_with_the_same_file_name() -> None:
    manifest.save_manifest([ENTRY, OTHER])
    moved = replace(ENTRY, path="new/அ.pdf")

    manifest.save_entry(moved)
    manifest.remove_entry("b.md")

    assert manifest.load_manifest() == {"அ.pdf": moved}


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b'{"files": [{"path"',
        b"\x00\x00\xff",
        b"[]",
        b"null",
        b'{"files": 5}',
        b'{"files": [{"path": "a.pdf"}]}',
    ],
)
def test_damaged_manifest_is_logged_and_has_no_entries(
    content: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    config.MANIFEST_PATH.write_bytes(content)
    assert manifest.load_manifest() == {}
    assert "damaged" in caplog.text


def test_locked_manifest_is_not_treated_as_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest.save_manifest([ENTRY])

    def locked(path: Path) -> bytes:
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "read_bytes", locked)
    with pytest.raises(PermissionError):
        manifest.save_entry(OTHER)
    monkeypatch.undo()


@pytest.mark.parametrize("step", ["writing", "swapping"])
def test_stopping_while_saving_keeps_the_old_manifest(
    step: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest.save_manifest([ENTRY])
    write_text = Path.write_text

    def stop_writing(path: Path, text: str, **options: str) -> None:
        write_text(path, text[:20], **options)
        raise KeyboardInterrupt

    def stop_swapping(*paths: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if step == "writing":
            patch.setattr(Path, "write_text", stop_writing)
        else:
            patch.setattr(os, "replace", stop_swapping)
        with pytest.raises(KeyboardInterrupt):
            manifest.save_entry(OTHER)

    assert manifest.load_manifest() == {ENTRY.file_name: ENTRY}
    manifest.save_entry(OTHER)  # the left-over temporary file does no harm
    assert len(manifest.load_manifest()) == 2


# --- Fingerprints ------------------------------------------------------------
@pytest.mark.parametrize("name", manifest.FINGERPRINT_SETTINGS)
def test_every_listed_setting_changes_the_fingerprint(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = manifest.get_settings_fingerprint()
    assert manifest.get_settings_fingerprint() == before

    value = getattr(config, name)
    extra = {str: "x", tuple: ("x",)}.get(type(value), 1)
    monkeypatch.setattr(config, name, value + extra)

    assert manifest.get_settings_fingerprint() != before


@pytest.mark.parametrize(
    "changed",
    [
        [ENTRY],
        [ENTRY, replace(OTHER, file_hash="new")],
        [ENTRY, replace(OTHER, settings="new")],
        [ENTRY, replace(OTHER, finished=True)],
        [ENTRY, replace(OTHER, file_name="c.md")],
    ],
)
def test_index_version_follows_every_entry(changed: list[ManifestEntry]) -> None:
    manifest.save_manifest([ENTRY, OTHER])
    before = manifest.get_index_version()

    manifest.save_manifest(changed)
    assert manifest.get_index_version() != before

    manifest.save_manifest([OTHER, ENTRY])
    assert manifest.get_index_version() == before


def test_index_version_ignores_the_folder_but_not_a_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest.save_manifest([ENTRY])
    before = manifest.get_index_version()

    manifest.save_manifest([replace(ENTRY, path="moved/அ.pdf")])
    assert manifest.get_index_version() == before

    monkeypatch.setattr(config, "CHUNK_SIZE_CHARS", 1000)
    assert manifest.get_index_version() != before


def test_index_version_changes_when_bm25_is_rebuilt() -> None:
    config.BM25_PATH.write_bytes(b"old")
    os.utime(config.BM25_PATH, (1, 1))
    before = manifest.get_index_version()

    os.utime(config.BM25_PATH, (2, 2))

    assert manifest.get_index_version() != before


def test_manifest_is_readable_json_with_forward_slashes() -> None:
    manifest.save_manifest([ENTRY])
    saved = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert saved["files"][0]["path"] == "sub/அ.pdf"
