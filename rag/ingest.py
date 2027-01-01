"""Build or update the index from the docs folder: python -m rag.ingest

The run can be stopped at any moment. Running it again continues the work.
"""

import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pymupdf
from pytesseract import TesseractNotFoundError

from rag import config
from rag.contracts import IngestReport
from rag.ingestion.embedder import count_cut_off_chunks, embed_texts, get_model
from rag.ingestion.error_log import open_error_log
from rag.ingestion.indexer import get_stored_vector_size, read_all_chunks, sync_bm25
from rag.ingestion.messages import describe_error, show
from rag.ingestion.ocr import TesseractMissingError, check_tesseract
from rag.ingestion.summary import RunDetails, format_summary
from rag.ingestion.sync import (
    DocsComparison,
    DocsFolderError,
    IndexedFile,
    StorageError,
    clean_ocr_cache,
    compare_docs,
    get_file_name,
    index_file,
    list_docs,
    list_files_without_text,
    move_file,
    remove_deleted_file,
    remove_orphaned_chunks,
    reset_when_chunks_are_lost,
    storing,
)

# Not __name__: that is "__main__" when this file is run as a program.
logger = logging.getLogger("rag.ingest")

EXIT_OK = 0
EXIT_STOPPED = 1
EXIT_CTRL_C = 130  # the usual code for a program stopped with Ctrl+C


class ModelLoadError(Exception):
    """The embedding model cannot be loaded."""


class ModelChangedError(Exception):
    """The stored vectors come from a model with another vector size."""


def main() -> int:
    """Index DOCS_DIR, show clear messages and return the exit code."""
    pymupdf.TOOLS.mupdf_display_errors(False)  # we report damaged PDFs ourselves
    try:
        ingest_documents(config.DOCS_DIR)
    except KeyboardInterrupt:
        return EXIT_CTRL_C  # the message is already shown
    except Exception as error:
        show(f"\nStopped. {explain_stop(error)}")
        show(f"Problems are listed in {config.INGEST_ERRORS_PATH}")
        return EXIT_STOPPED
    return EXIT_OK


def ingest_documents(docs_dir: Path) -> IngestReport:
    """Index new and changed files and remove deleted ones, showing the progress.

    One bad file is logged and listed in `failed`. A problem that would hit every
    next file, such as a full disk, is logged and raised.
    """
    start = time.monotonic()
    indexed: dict[str, IndexedFile] = {}  # filled file by file, also read on Ctrl+C
    with open_error_log() as error_log:
        try:
            details = run_steps(docs_dir, indexed)
        except KeyboardInterrupt:
            show(
                f"\nStopped with Ctrl+C. Files finished in this run: {len(indexed)}. "
                "Finished OCR pages are saved.\n"
                "Run the same command again to continue from here."
            )
            raise
        except Exception as error:
            logger.error("The run stopped: %s", explain_stop(error))
            raise
        log_path = config.INGEST_ERRORS_PATH if error_log.is_used else None

    show(format_summary(details, docs_dir, time.monotonic() - start, log_path))
    return make_report(details)


def explain_stop(error: Exception) -> str:
    """Return a clear message for an error that stopped the run."""
    clear_errors = (
        TesseractMissingError,
        DocsFolderError,
        ModelLoadError,
        ModelChangedError,
    )
    if isinstance(error, clear_errors):
        return str(error)
    if isinstance(error, TesseractNotFoundError):
        return (
            "Tesseract does not start any more. Check that it is installed, then run "
            "the same command again to continue."
        )
    if isinstance(error, StorageError):
        return (
            f"{error}. Check that the disk is not full, then run the same command "
            "again. It repairs the index. If it happens again, delete the folder "
            "data/chroma/ and run the same command again."
        )
    return f"Unexpected problem: {type(error).__name__}: {describe_error(error)}"


# --- The steps of a run ------------------------------------------------------
def run_steps(docs_dir: Path, indexed: dict[str, IndexedFile]) -> RunDetails:
    """Do the whole run. Every finished file is added to `indexed`."""
    check_tesseract()
    list_docs(docs_dir)  # raises DocsFolderError before anything is changed
    if reset_when_chunks_are_lost():
        show("The chunks in data/chroma/ are gone. Every file is indexed again.")
    update_bm25()

    comparison = compare_docs(docs_dir)
    to_index = sorted(comparison.new + comparison.changed)
    if to_index:
        load_model()  # now, so a problem shows before hours of OCR
        check_vector_size()

    for path in comparison.deleted:
        remove_deleted_file(path)
    for path in comparison.moved:
        move_file(path)
    failed = index_files(docs_dir, to_index, indexed)

    remove_orphaned_chunks(docs_dir)
    update_bm25()
    clean_ocr_cache(docs_dir)
    return make_details(comparison, indexed, failed)


def update_bm25() -> None:
    """Rebuild BM25 when it does not match ChromaDB."""
    with storing("BM25"):
        sync_bm25()


def load_model() -> None:
    """Load the embedding model. Raises ModelLoadError when that fails."""
    show("Loading the embedding model...")
    try:
        get_model()
    except Exception as error:
        raise ModelLoadError(
            f"The embedding model {config.EMBEDDING_MODEL} cannot be loaded: "
            f"{describe_error(error)}. The first time, it needs the internet."
        ) from error


def check_vector_size() -> None:
    """Raise ModelChangedError when the model does not fit the stored vectors.

    ChromaDB would refuse the new vectors, but only after the old chunks of the
    first file are removed.
    """
    stored_size = get_stored_vector_size()
    if stored_size is None:
        return
    model_size = len(embed_texts(["size"], config.EMBEDDING_PASSAGE_PREFIX)[0])
    if model_size != stored_size:
        raise ModelChangedError(
            "The embedding model has changed and does not fit the stored index. "
            "Nothing was changed. Delete the folder data/chroma/ and run the same "
            "command again. The saved OCR is kept."
        )


def index_files(
    docs_dir: Path, paths: Sequence[str], indexed: dict[str, IndexedFile]
) -> dict[str, str]:
    """Index the files one by one. Returns the reason for every file that failed."""
    failed: dict[str, str] = {}
    for number, path in enumerate(paths, start=1):
        show(f"[{number}/{len(paths)}] {get_file_name(path)}")
        try:
            indexed[path] = index_file(docs_dir, path, show_ocr_page)
        except (StorageError, TesseractNotFoundError):
            raise  # every next file would fail too
        except Exception as error:
            failed[path] = describe_error(error)
            logger.error("File failed: %s: %s", path, failed[path])
            show(f"    Failed: {failed[path]}")
    return failed


def show_ocr_page(page_number: int, page_count: int) -> None:
    """Show which page Tesseract reads now."""
    show(f"    OCR: page {page_number} of {page_count}")


# --- Results -----------------------------------------------------------------
def make_details(
    comparison: DocsComparison,
    indexed: dict[str, IndexedFile],
    failed: dict[str, str],
) -> RunDetails:
    """Collect everything the summary shows."""
    skipped = {
        path: tuple(n for n in file.skipped_pages if n not in file.timed_out_pages)
        for path, file in indexed.items()
    }
    timed_out = {path: file.timed_out_pages for path, file in indexed.items()}
    return RunDetails(
        added=tuple(path for path in comparison.new if path in indexed),
        changed=tuple(path for path in comparison.changed if path in indexed),
        moved=comparison.moved,
        removed=comparison.deleted,
        unchanged=comparison.unchanged,
        failed={**failed, **explain_unused_files(comparison)},
        skipped_pages={path: pages for path, pages in skipped.items() if pages},
        timed_out_pages={path: pages for path, pages in timed_out.items() if pages},
        files_without_text=list_files_without_text(),
        # Counting needs the model, which is only loaded when files were indexed.
        cut_off_chunks=count_cut_off_chunks(read_all_chunks()) if indexed else None,
    )


def explain_unused_files(comparison: DocsComparison) -> dict[str, str]:
    """Return the reason for every unreadable and every duplicate-name file."""
    used_files = (
        comparison.new
        + comparison.changed
        + comparison.unchanged
        + comparison.moved
        + comparison.unreadable
    )
    used_by_name = {get_file_name(path): path for path in used_files}
    reasons = {
        path: "cannot be opened, maybe another program is using it"
        for path in comparison.unreadable
    }
    for path in comparison.duplicates:
        reasons[path] = (
            f"has the same name as {used_by_name[get_file_name(path)]}. "
            "Rename one of them to index both"
        )
    return reasons


def make_report(details: RunDetails) -> IngestReport:
    """Return the file names of a run, as agreed in contracts.py."""
    return IngestReport(
        added=tuple(get_file_name(path) for path in details.added),
        changed=tuple(get_file_name(path) for path in details.changed),
        removed=tuple(get_file_name(path) for path in details.removed),
        failed=tuple(get_file_name(path) for path in details.failed),
    )


if __name__ == "__main__":
    sys.exit(main())
