"""Keep the index in step with the docs folder, one file at a time.

`compare_docs` only looks. The other functions change the index, in an order
that can be stopped anywhere: the next run always repairs what was left.
"""

import logging
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from rag import config
from rag.contracts import Chunk
from rag.ingestion.chunker import chunk_document
from rag.ingestion.embedder import embed_texts
from rag.ingestion.indexer import add_chunks, has_chunks, list_sources, remove_file
from rag.ingestion.loaders import load_document
from rag.ingestion.manifest import (
    ManifestEntry,
    get_settings_fingerprint,
    load_manifest,
    mark_all_unfinished,
    remove_entry,
    save_entry,
)
from rag.ingestion.messages import describe_error
from rag.ingestion.ocr import OcrProgress, hash_file

logger = logging.getLogger(__name__)

WORD_LOCK_FILE_PREFIX = "~$"  # Word makes such a file while a document is open


class DocsFolderError(Exception):
    """The docs folder is missing, empty or unreadable. Nothing was deleted."""


class StorageError(Exception):
    """The index could not be updated, for example because the disk is full.

    The run must stop: every next file could lose its old chunks too.
    """


@dataclass(frozen=True)
class DocsComparison:
    """What must happen to each file. Paths are relative to docs/, with /."""

    new: tuple[str, ...]
    changed: tuple[str, ...]  # also a moved file that must be indexed again
    unchanged: tuple[str, ...]
    moved: tuple[str, ...]  # new paths; only the manifest must be updated
    deleted: tuple[str, ...]  # old paths
    duplicates: tuple[str, ...]  # skipped, another file has the same name
    unreadable: tuple[str, ...]


@dataclass(frozen=True)
class IndexedFile:
    """What was stored for one file, and what happened to its OCR pages."""

    chunks: tuple[Chunk, ...]
    ocr_pages: tuple[int, ...]
    skipped_pages: tuple[int, ...]  # rejected, failed or timed out
    timed_out_pages: tuple[int, ...]  # also listed in skipped_pages


# --- Look at the docs folder -------------------------------------------------
def list_docs(docs_dir: Path) -> list[str]:
    """Return the relative paths of all supported files, sorted.

    Raises DocsFolderError when the folder or a subfolder cannot be listed, or
    when there are no files while the index is not empty. Otherwise a drive that
    is not connected would look as if all files were deleted.
    """
    if not docs_dir.is_dir():
        raise DocsFolderError(f"The docs folder does not exist: {docs_dir}")

    def stop(error: OSError) -> None:
        raise DocsFolderError(f"A folder in docs/ cannot be opened: {error}") from error

    paths: list[str] = []
    for folder, _, file_names in os.walk(docs_dir, onerror=stop):
        for name in file_names:
            if is_supported(name):
                paths.append((Path(folder) / name).relative_to(docs_dir).as_posix())
    if not paths and (load_manifest() or has_chunks()):
        raise DocsFolderError(
            f"There are no supported files in {docs_dir}, but the index is not "
            "empty. Nothing was deleted."
        )
    return sorted(paths)


def is_supported(file_name: str) -> bool:
    """Tell whether a file is a document we can read."""
    if file_name.startswith(WORD_LOCK_FILE_PREFIX):
        return False
    return Path(file_name).suffix.lower() in config.SUPPORTED_EXTENSIONS


def hash_docs(docs_dir: Path, paths: Sequence[str]) -> dict[str, str | None]:
    """Return the content hash of each file, or None when it cannot be opened."""
    hashes: dict[str, str | None] = {}
    for path in paths:
        try:
            hashes[path] = hash_file(docs_dir / path)
        except OSError as error:
            logger.warning("Cannot open %s: %s", path, error)
            hashes[path] = None
    return hashes


def compare_docs(docs_dir: Path) -> DocsComparison:
    """Compare the docs folder with the manifest. Changes nothing.

    Raises DocsFolderError, see `list_docs`.
    """
    paths = list_docs(docs_dir)
    hashes = hash_docs(docs_dir, paths)
    manifest = load_manifest()
    settings = get_settings_fingerprint()

    paths_by_name: dict[str, list[str]] = {}
    for path in paths:
        paths_by_name.setdefault(get_file_name(path), []).append(path)

    groups: dict[str, list[str]] = {
        name: [] for name in ("new", "changed", "unchanged", "moved", "unreadable")
    }
    duplicates: list[str] = []
    for name, same_name in paths_by_name.items():
        entry = manifest.get(name)
        # An indexed file keeps its place, otherwise the first path is used.
        chosen = entry.path if entry and entry.path in same_name else same_name[0]
        for other in same_name:
            if other != chosen:
                logger.warning("Same file name: using %s, skipping %s", chosen, other)
                duplicates.append(other)
        groups[find_group(entry, chosen, hashes[chosen], settings)].append(chosen)

    return DocsComparison(
        **{name: tuple(group) for name, group in groups.items()},
        deleted=tuple(
            entry.path for name, entry in manifest.items() if name not in paths_by_name
        ),
        duplicates=tuple(duplicates),
    )


def find_group(
    entry: ManifestEntry | None, path: str, file_hash: str | None, settings: str
) -> str:
    """Return the DocsComparison field that one file belongs to.

    `entry` is the entry with the same file name. Its path can be different.
    """
    if file_hash is None:
        return "unreadable"
    if entry is None:
        return "new"
    is_up_to_date = (
        entry.finished and entry.file_hash == file_hash and entry.settings == settings
    )
    if not is_up_to_date:
        return "changed"
    return "unchanged" if entry.path == path else "moved"


def get_file_name(path: str) -> str:
    """Return the file name of a relative path."""
    return PurePosixPath(path).name


# --- Change one file ---------------------------------------------------------
@contextmanager
def storing(what: str) -> Iterator[None]:
    """Turn any error inside the `with` block into a StorageError."""
    try:
        yield
    except Exception as error:
        raise StorageError(
            f"Cannot update the index ({what}): {describe_error(error)}"
        ) from error


def index_file(
    docs_dir: Path, path: str, on_ocr_page: OcrProgress | None = None
) -> IndexedFile:
    """Index one new or changed file, replacing its old version.

    An error while reading or embedding goes to the caller, and the old version
    stays in the index. If the program stops later, or storing fails with a
    StorageError, the next run indexes the file again.
    """
    name = get_file_name(path)
    # Hash first: if the file changes while it is read, the next run sees it.
    file_hash = hash_file(docs_dir / path)
    document = load_document(docs_dir / path, on_ocr_page)
    chunks = chunk_document(name, document.parts)
    vectors = embed_texts(
        [chunk.text for chunk in chunks], config.EMBEDDING_PASSAGE_PREFIX
    )

    settings = get_settings_fingerprint()
    entry = ManifestEntry(path, name, file_hash, settings, finished=False)
    with storing(path):
        save_entry(entry)
        remove_file(name)
        add_chunks(chunks, vectors)
        save_entry(replace(entry, finished=True))
    return IndexedFile(
        chunks=tuple(chunks),
        ocr_pages=document.ocr_pages,
        skipped_pages=document.skipped_pages,
        timed_out_pages=document.timed_out_pages,
    )


def move_file(path: str) -> None:
    """Store the new path of a file that `compare_docs` listed as moved."""
    with storing(path):
        entry = load_manifest()[get_file_name(path)]
        save_entry(replace(entry, path=path))


def remove_deleted_file(path: str) -> None:
    """Remove a file that `compare_docs` listed as deleted from the index.

    The entry is marked unfinished first. Otherwise, if the program stopped
    after removing the chunks and the user put the file back, it would look
    unchanged and never be indexed again.
    """
    name = get_file_name(path)
    with storing(path):
        save_entry(replace(load_manifest()[name], finished=False))
        remove_file(name)
        remove_entry(name)


# --- Repair and clean up -----------------------------------------------------
def reset_when_chunks_are_lost() -> bool:
    """Make every file count as changed when ChromaDB is empty but should not be.

    This happens when data/chroma/ is deleted. It is saved in the manifest, so a
    run that is stopped halfway still continues with the remaining files.
    """
    has_finished_files = any(entry.finished for entry in load_manifest().values())
    if not has_finished_files or has_chunks():
        return False
    logger.warning("ChromaDB has no chunks, so every file is indexed again")
    mark_all_unfinished()
    return True


def list_files_without_text() -> tuple[str, ...]:
    """Return the names of the finished files that have no chunks."""
    sources = list_sources()
    return tuple(
        name
        for name, entry in load_manifest().items()
        if entry.finished and name not in sources
    )


def remove_orphaned_chunks(docs_dir: Path) -> tuple[str, ...]:
    """Remove chunks whose file has no manifest entry and is not in docs/.

    This can happen when the manifest is lost. Chunks of a file that is still in
    docs/ stay: indexing it replaces them, and if it cannot be read, its old
    version must stay. Returns the file names. Raises DocsFolderError.
    """
    in_docs = {get_file_name(path) for path in list_docs(docs_dir)}
    orphans = sorted(list_sources() - in_docs - set(load_manifest()))
    for name in orphans:
        logger.info("Removing chunks without a manifest entry: %s", name)
        remove_file(name)
    return tuple(orphans)


def clean_ocr_cache(docs_dir: Path) -> int:
    """Delete saved OCR of files that are gone, and return how many were deleted.

    A file is only gone when its hash is in no manifest entry and belongs to no
    file now in docs/. Raises DocsFolderError.
    """
    docs_paths = list_docs(docs_dir)
    in_manifest = {entry.file_hash for entry in load_manifest().values()}
    saved = [
        path for path in config.OCR_CACHE_DIR.glob("*.jsonl") if path.stem not in in_manifest
    ]
    if not saved:
        return 0  # no need to read all documents again

    in_docs = set(hash_docs(docs_dir, docs_paths).values())
    if None in in_docs:
        logger.warning("OCR clean-up skipped: a file in docs/ cannot be opened")
        return 0
    deleted = 0
    for path in saved:
        if path.stem in in_docs:
            continue
        try:
            path.unlink()
            deleted += 1
        except OSError as error:
            logger.warning("Cannot delete saved OCR %s: %s", path.name, error)
    return deleted
