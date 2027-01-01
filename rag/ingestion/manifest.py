"""Remember which files are in the index, in MANIFEST_PATH.

Each indexed file has one entry. An entry that is not finished means that the
program may have stopped halfway, so the file must be indexed again.
"""

import hashlib
import json
import logging
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

from rag import config

logger = logging.getLogger(__name__)

# The config values that change the stored chunks or vectors. When one of them
# changes, every file is indexed again with the saved OCR results.
FINGERPRINT_SETTINGS = (
    # Where a text is cut.
    "CHUNK_SIZE_CHARS",
    "CHUNK_OVERLAP_CHARS",
    # Which pages go to OCR, what OCR reads, and which OCR text is accepted.
    "OCR_MIN_TEXT_CHARS",
    "OCR_LANGUAGES",
    "OCR_DPI",
    "OCR_TIMEOUT_SECONDS",
    "OCR_MIN_CONFIDENCE",
    "OCR_MIN_LENGTH_RATIO",
    "GARBLED_MIN_INDIC_CHARS",
    "GARBLED_MIN_BROKEN_RATE",
    "LEGACY_FONT_NAMES",
    "LEGACY_FONT_MIN_SHARE",
    # What counts as a table.
    "TABLE_MIN_ROWS",
    "TABLE_MIN_COLS",
    # The vectors, and the collection they are stored in.
    "EMBEDDING_MODEL",
    "EMBEDDING_PASSAGE_PREFIX",
    "CHROMA_COLLECTION",
    # Raised by hand when the code itself changes the chunks.
    "INGEST_LOGIC_VERSION",
)


@dataclass(frozen=True)
class ManifestEntry:
    """What is known about one indexed file."""

    path: str  # relative to the docs folder, always with /
    file_name: str  # the `source` of its chunks
    file_hash: str
    settings: str  # fingerprint of the settings it was indexed with
    finished: bool


Manifest = dict[str, ManifestEntry]  # by file name, which is unique in the index


# --- Load and save -----------------------------------------------------------
def load_manifest() -> Manifest:
    """Return all entries by file name, or none when the file is missing or damaged.

    A manifest that exists but cannot be opened raises OSError. Treating it as
    empty would throw away good entries.
    """
    try:
        content = config.MANIFEST_PATH.read_bytes()
    except FileNotFoundError:
        logger.info("There is no manifest yet, so every file counts as new")
        return {}
    try:
        entries = [ManifestEntry(**fields) for fields in json.loads(content)["files"]]
        return {entry.file_name: entry for entry in entries}
    except (ValueError, KeyError, TypeError):
        logger.warning("The manifest is damaged, so every file counts as new")
        return {}


def save_manifest(entries: Iterable[ManifestEntry]) -> None:
    """Save all entries.

    They are written to a temporary file first, so the manifest is never half
    written.
    """
    ordered = sorted(entries, key=lambda entry: entry.path)
    content = {"files": [asdict(entry) for entry in ordered]}
    config.MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = config.MANIFEST_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    os.replace(temporary_path, config.MANIFEST_PATH)


def save_entry(entry: ManifestEntry) -> None:
    """Add an entry. It replaces the entry with the same file name, if any."""
    save_manifest({**load_manifest(), entry.file_name: entry}.values())


def remove_entry(file_name: str) -> None:
    """Remove the entry of one file."""
    entries = load_manifest().values()
    save_manifest(entry for entry in entries if entry.file_name != file_name)


def mark_all_unfinished() -> None:
    """Make the next comparison list every file as changed."""
    entries = load_manifest().values()
    save_manifest(replace(entry, finished=False) for entry in entries)


# --- Fingerprints ------------------------------------------------------------
def get_settings_fingerprint() -> str:
    """Return a value that changes when one of FINGERPRINT_SETTINGS changes."""
    return make_hash({name: getattr(config, name) for name in FINGERPRINT_SETTINGS})


def get_index_version() -> str:
    """Return a value that changes whenever the indexed documents change.

    It only reads the manifest and the date of the BM25 file, so the app can
    call it for every question. The date matters when BM25 is rebuilt after the
    last file was finished. Moving a file does not change any answer, so the
    path is left out.
    """
    files = sorted(
        (entry.file_name, entry.file_hash, entry.settings, entry.finished)
        for entry in load_manifest().values()
    )
    try:
        bm25_date = config.BM25_PATH.stat().st_mtime_ns
    except FileNotFoundError:
        bm25_date = 0
    return make_hash([get_settings_fingerprint(), files, bm25_date])


def make_hash(content: object) -> str:
    """Return a short fingerprint of anything that can be written as JSON."""
    return hashlib.sha256(json.dumps(content).encode()).hexdigest()
