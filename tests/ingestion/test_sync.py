"""Tests for keeping the index in step with the docs folder.

The embedding model and Tesseract are replaced. ChromaDB and BM25 are real.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import pymupdf
import pytesseract
import pytest

from rag import config
from rag.ingestion import indexer, sync
from rag.ingestion.chunker import chunk_document
from rag.ingestion.loaders import load_document
from rag.ingestion.manifest import get_index_version, load_manifest
from rag.ingestion.ocr import get_cache_path, hash_file

OLD = "".join(f"# Old {n}\nold text {n}\n" for n in range(1, 7))  # 6 chunks
NEW = "".join(f"# New {n}\nnew text {n}\n" for n in range(1, 5))  # 4 chunks


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    """Return an empty docs folder."""
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


@pytest.fixture(autouse=True)
def embedded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the model. The returned list collects every embedded text."""
    texts_seen: list[str] = []

    def embed(texts: Sequence[str], prefix: str) -> list[list[float]]:
        assert prefix == config.EMBEDDING_PASSAGE_PREFIX
        texts_seen.extend(texts)
        return [[1.0, float(len(text)), float(ord(text[0]))] for text in texts]

    monkeypatch.setattr(sync, "embed_texts", embed)
    return texts_seen


def write(docs: Path, path: str, text: str) -> None:
    """Write a text file in the docs folder."""
    file = docs / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")


def move(docs: Path, old: str, new: str) -> None:
    """Move a file to another place in the docs folder."""
    (docs / new).parent.mkdir(parents=True, exist_ok=True)
    (docs / old).rename(docs / new)


def run(docs: Path) -> sync.DocsComparison:
    """Do what a full ingest run will do, without its error handling."""
    comparison = sync.compare_docs(docs)
    for path in comparison.deleted:
        sync.remove_deleted_file(path)
    for path in comparison.moved:
        sync.move_file(path)
    for path in comparison.new + comparison.changed:
        sync.index_file(docs, path)
    sync.remove_orphaned_chunks(docs)
    sync.clean_ocr_cache(docs)
    indexer.sync_bm25()
    return comparison


def assert_index_is(docs: Path, *paths: str) -> None:
    """Check that the index holds exactly the chunks of these files, all finished."""
    expected = []
    for path in paths:
        expected += chunk_document(Path(path).name, load_document(docs / path).parts)
    assert indexer.read_all_chunks() == sorted(expected, key=lambda c: c.chunk_id)
    entries = load_manifest().values()
    assert sorted(entry.path for entry in entries) == sorted(paths)
    assert all(entry.finished for entry in entries)
    assert indexer.bm25_matches_chroma()


def snapshot() -> tuple[object, ...]:
    """Return everything stored, to check that nothing changed."""
    return indexer.read_all_chunks(), load_manifest()


def raise_error(error: BaseException) -> Callable[..., None]:
    """Return a function that always raises this error."""

    def fail(*args: object, **options: object) -> None:
        raise error

    return fail


def lock(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Make files with these names impossible to open, as if in use."""

    def hash_unlocked(path: Path) -> str:
        if path.name in names:
            raise PermissionError("in use by another program")
        return hash_file(path)

    monkeypatch.setattr(sync, "hash_file", hash_unlocked)


# --- Normal runs -------------------------------------------------------------
def test_new_changed_unchanged_and_deleted_files(docs: Path, embedded: list[str]) -> None:
    write(docs, "a.md", OLD)
    write(docs, "sub/deep/b.MD", OLD)
    write(docs, "gone.txt", "gone")
    write(docs, "picture.png", "not a document")
    write(docs, "~$letter.docx", "lock file of Word")
    assert run(docs).new == ("a.md", "gone.txt", "sub/deep/b.MD")
    assert_index_is(docs, "a.md", "sub/deep/b.MD", "gone.txt")

    write(docs, "a.md", NEW)
    (docs / "gone.txt").unlink()
    embedded.clear()
    comparison = run(docs)

    assert comparison == sync.DocsComparison(
        new=(),
        changed=("a.md",),
        unchanged=("sub/deep/b.MD",),
        moved=(),
        deleted=("gone.txt",),
        duplicates=(),
        unreadable=(),
    )
    assert len(embedded) == 4  # only the changed file
    assert_index_is(docs, "a.md", "sub/deep/b.MD")


def test_comparing_changes_nothing(docs: Path) -> None:
    write(docs, "a.md", OLD)
    sync.compare_docs(docs)
    assert list(config.DATA_DIR.iterdir()) == []


def test_file_without_chunks_is_not_indexed_again(docs: Path) -> None:
    write(docs, "empty.txt", "")
    run(docs)
    assert_index_is(docs, "empty.txt")
    assert run(docs).unchanged == ("empty.txt",)


def test_changed_setting_marks_every_file_as_changed(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(docs, "a.md", OLD)
    run(docs)
    monkeypatch.setattr(config, "CHUNK_SIZE_CHARS", 10)
    monkeypatch.setattr(config, "CHUNK_OVERLAP_CHARS", 2)

    assert run(docs).changed == ("a.md",)
    assert_index_is(docs, "a.md")


def test_index_version_only_changes_with_the_index(docs: Path) -> None:
    write(docs, "a.md", OLD)
    run(docs)
    before = get_index_version()
    run(docs)
    assert get_index_version() == before

    write(docs, "a.md", NEW)
    run(docs)
    assert get_index_version() != before


# --- Stopping halfway --------------------------------------------------------
def stop_at(step: str, patch: pytest.MonkeyPatch) -> None:
    """Make index_file stop at one step, as if the program was closed."""
    stop = raise_error(KeyboardInterrupt())
    add_chunks, save_entry = sync.add_chunks, sync.save_entry

    def add_half(chunks: Sequence, vectors: Sequence) -> None:
        add_chunks(chunks[: len(chunks) // 2], vectors[: len(chunks) // 2])
        raise KeyboardInterrupt

    def save_unfinished_only(entry: sync.ManifestEntry) -> None:
        if entry.finished:
            raise KeyboardInterrupt
        save_entry(entry)

    if step == "before removing":
        patch.setattr(sync, "remove_file", stop)
    elif step == "after removing":
        patch.setattr(sync, "add_chunks", stop)
    elif step == "halfway adding":
        patch.setattr(sync, "add_chunks", add_half)
    else:
        patch.setattr(sync, "save_entry", save_unfinished_only)


@pytest.mark.parametrize(
    ("step", "chunks_left"),
    [
        ("before removing", 6),
        ("after removing", 0),
        ("halfway adding", 2),
        ("before finishing", 4),
    ],
)
@pytest.mark.parametrize("next_content", [NEW, OLD])
def test_next_run_repairs_a_stopped_file(
    step: str,
    chunks_left: int,
    next_content: str,
    docs: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write(docs, "a.md", OLD)
    run(docs)
    write(docs, "a.md", NEW)
    with monkeypatch.context() as patch:
        stop_at(step, patch)
        with pytest.raises(KeyboardInterrupt):
            run(docs)
    assert len(indexer.read_all_chunks()) == chunks_left  # it stopped where we meant
    assert not load_manifest()["a.md"].finished

    write(docs, "a.md", next_content)  # OLD: the user also puts the old file back
    assert run(docs).changed == ("a.md",)

    assert_index_is(docs, "a.md")
    assert run(docs).unchanged == ("a.md",)


@pytest.mark.parametrize("step", ["remove_file", "remove_entry"])
@pytest.mark.parametrize("comes_back", [False, True])
def test_stopping_while_deleting_a_file(
    step: str, comes_back: bool, docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(docs, "a.md", OLD)
    write(docs, "b.md", OLD)
    run(docs)
    (docs / "a.md").unlink()
    with monkeypatch.context() as patch:
        patch.setattr(sync, step, raise_error(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            run(docs)

    if comes_back:
        write(docs, "a.md", OLD)
    run(docs)

    assert_index_is(docs, *(["a.md", "b.md"] if comes_back else ["b.md"]))


# --- Files that fail ---------------------------------------------------------
@pytest.mark.parametrize("step", ["hash_file", "load_document", "embed_texts"])
@pytest.mark.parametrize("new_place", ["a.md", "other/a.md"])
def test_failed_file_keeps_its_old_version(
    step: str, new_place: str, docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(docs, "a.md", OLD)
    run(docs)
    before = snapshot()
    (docs / "a.md").unlink()
    write(docs, new_place, NEW)
    comparison = sync.compare_docs(docs)
    assert comparison.changed == (new_place,)
    assert comparison.deleted == ()

    with monkeypatch.context() as patch:
        patch.setattr(sync, step, raise_error(ValueError("broken")))
        with pytest.raises(ValueError, match="broken"):
            sync.index_file(docs, new_place)

    assert snapshot() == before
    run(docs)
    assert_index_is(docs, new_place)


def test_locked_file_is_unreadable_and_not_deleted(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(docs, "locked.md", OLD)
    write(docs, "moved.md", OLD)
    run(docs)
    before = snapshot()
    move(docs, "moved.md", "sub/moved.md")
    lock(monkeypatch, "locked.md", "moved.md")

    comparison = run(docs)

    assert comparison.unreadable == ("locked.md", "sub/moved.md")
    assert comparison.deleted == comparison.moved == ()
    assert snapshot() == before


def test_locked_file_does_not_stop_the_others(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(docs, "a.md", OLD)
    write(docs, "b.md", OLD)
    lock(monkeypatch, "a.md")
    assert run(docs).new == ("b.md",)
    assert indexer.list_sources() == {"b.md"}


# --- Moved files and duplicates ----------------------------------------------
def test_moved_file_only_gets_a_new_path(docs: Path, embedded: list[str]) -> None:
    write(docs, "a.md", OLD)
    run(docs)
    move(docs, "a.md", "sub/a.md")
    embedded.clear()

    comparison = run(docs)

    assert comparison.moved == ("sub/a.md",)
    assert comparison.deleted == comparison.new == ()
    assert embedded == []
    assert_index_is(docs, "sub/a.md")


def test_moved_and_changed_file_is_indexed_again(docs: Path) -> None:
    write(docs, "z/a.md", OLD)
    run(docs)
    move(docs, "z/a.md", "b/a.md")
    write(docs, "b/a.md", NEW)

    assert run(docs).changed == ("b/a.md",)
    assert_index_is(docs, "b/a.md")


def test_moved_unfinished_file_is_indexed_again(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(docs, "a.md", OLD)
    with monkeypatch.context() as patch:
        stop_at("halfway adding", patch)
        with pytest.raises(KeyboardInterrupt):
            run(docs)
    move(docs, "a.md", "sub/a.md")

    assert run(docs).changed == ("sub/a.md",)
    assert_index_is(docs, "sub/a.md")


def test_duplicate_names(docs: Path, caplog: pytest.LogCaptureFixture) -> None:
    write(docs, "m/a.md", OLD)
    write(docs, "z/a.md", NEW)
    comparison = run(docs)
    assert (comparison.new, comparison.duplicates) == (("m/a.md",), ("z/a.md",))
    assert "m/a.md" in caplog.text and "z/a.md" in caplog.text

    write(docs, "b/a.md", NEW)  # earlier in the alphabet, but m/a.md keeps its place
    comparison = run(docs)
    assert comparison.unchanged == ("m/a.md",)
    assert comparison.duplicates == ("b/a.md", "z/a.md")
    assert_index_is(docs, "m/a.md")


@pytest.mark.parametrize("duplicate_text", [OLD, NEW])
def test_duplicate_takes_the_place_of_a_deleted_file(
    duplicate_text: str, docs: Path
) -> None:
    write(docs, "a/a.md", OLD)
    write(docs, "b/a.md", duplicate_text)
    run(docs)
    (docs / "a/a.md").unlink()

    comparison = run(docs)

    assert comparison.deleted == ()
    assert comparison.moved + comparison.changed == ("b/a.md",)
    assert_index_is(docs, "b/a.md")


# --- Missing or empty docs folder --------------------------------------------
@pytest.mark.parametrize("folder", ["missing", "empty", "no supported files"])
@pytest.mark.parametrize("lost", ["nothing", "manifest", "chunks"])
def test_missing_or_empty_docs_folder_deletes_nothing(
    folder: str, lost: str, docs: Path
) -> None:
    write(docs, "a.md", OLD)
    run(docs)
    (docs / "a.md").unlink()
    if folder == "missing":
        docs.rmdir()
    elif folder == "no supported files":
        write(docs, "picture.png", "")
    if lost == "manifest":
        config.MANIFEST_PATH.unlink()
    elif lost == "chunks":
        indexer.remove_file("a.md")
    saved_ocr = get_cache_path("some-hash")
    saved_ocr.parent.mkdir()
    saved_ocr.write_text("")
    before = snapshot()

    for function in (sync.compare_docs, sync.remove_orphaned_chunks, sync.clean_ocr_cache):
        with pytest.raises(sync.DocsFolderError):
            function(docs)

    assert snapshot() == before
    assert saved_ocr.exists()


def test_empty_docs_folder_is_fine_while_the_index_is_empty(docs: Path) -> None:
    assert run(docs) == sync.DocsComparison((), (), (), (), (), (), ())


def test_subfolder_that_cannot_be_listed_stops_the_comparison(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(docs, "a.md", OLD)
    write(docs, "sub/b.md", OLD)
    scandir = sync.os.scandir

    def deny(path: object) -> object:
        if Path(path).name == "sub":
            raise PermissionError("access denied")
        return scandir(path)

    monkeypatch.setattr(sync.os, "scandir", deny)
    with pytest.raises(sync.DocsFolderError, match="access denied"):
        sync.compare_docs(docs)


# --- Lost manifest -----------------------------------------------------------
@pytest.mark.parametrize("damage", ["lost", "damaged"])
def test_lost_manifest_is_rebuilt_and_orphans_go(damage: str, docs: Path) -> None:
    write(docs, "a.md", OLD)
    write(docs, "gone.md", OLD)
    run(docs)
    if damage == "lost":
        config.MANIFEST_PATH.unlink()
    else:
        config.MANIFEST_PATH.write_text('{"files": [', encoding="utf-8")
    (docs / "gone.md").unlink()

    assert run(docs).new == ("a.md",)
    assert_index_is(docs, "a.md")


def test_locked_file_keeps_its_chunks_when_the_manifest_is_lost(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(docs, "a.md", OLD)
    run(docs)
    config.MANIFEST_PATH.unlink()
    lock(monkeypatch, "a.md")

    run(docs)

    assert indexer.list_sources() == {"a.md"}


def test_bm25_is_repaired_without_embedding(docs: Path, embedded: list[str]) -> None:
    write(docs, "a.md", OLD)
    run(docs)
    config.BM25_PATH.unlink()
    embedded.clear()

    run(docs)

    assert embedded == []
    assert_index_is(docs, "a.md")


# --- OCR clean-up ------------------------------------------------------------
def write_scan(path: Path, page_count: int = 2) -> None:
    """Write a PDF with pages that have no text, so they go to OCR."""
    with pymupdf.open() as document:
        for _ in range(page_count):
            document.new_page()
        document.save(path)


def fake_tesseract(monkeypatch: pytest.MonkeyPatch, stop_after: int = 99) -> list[int]:
    """Read one word on every page. Returns the numbers of the OCR calls so far."""
    calls: list[int] = []

    def read(*args: object, **options: object) -> dict[str, list]:
        if len(calls) == stop_after:
            raise KeyboardInterrupt
        calls.append(len(calls) + 1)
        numbers = {name: [1] for name in ("block_num", "par_num", "line_num")}
        return {"text": ["scanned"], "conf": [95], **numbers}

    monkeypatch.setattr(pytesseract, "image_to_data", read)
    return calls


def test_saved_ocr_of_a_half_finished_scan_is_kept(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_scan(docs / "scan.pdf")
    fake_tesseract(monkeypatch, stop_after=1)
    with pytest.raises(KeyboardInterrupt):
        run(docs)
    assert load_manifest() == {}

    assert sync.clean_ocr_cache(docs) == 0
    calls = fake_tesseract(monkeypatch)
    run(docs)

    assert calls == [1]  # page 1 came from the saved result
    assert_index_is(docs, "scan.pdf")


def test_saved_ocr_is_deleted_only_when_the_file_is_gone(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_tesseract(monkeypatch)
    write_scan(docs / "scan.pdf", page_count=1)
    write_scan(docs / "other.pdf", page_count=3)
    saved = {name: get_cache_path(hash_file(docs / name)) for name in ("scan.pdf", "other.pdf")}
    run(docs)
    (docs / "scan.pdf").unlink()

    assert sync.clean_ocr_cache(docs) == 0  # still in the manifest
    assert saved["scan.pdf"].exists()
    run(docs)

    assert not saved["scan.pdf"].exists()
    assert saved["other.pdf"].exists()


def test_ocr_clean_up_is_skipped_while_a_file_is_locked(
    docs: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    write(docs, "a.md", OLD)
    saved_ocr = get_cache_path("unknown-hash")
    saved_ocr.parent.mkdir()
    saved_ocr.write_text("")
    with monkeypatch.context() as patch:
        lock(patch, "a.md")
        run(docs)
    assert saved_ocr.exists()
    assert "OCR clean-up skipped" in caplog.text

    run(docs)
    assert not saved_ocr.exists()


def test_result_lists_chunks_and_ocr_pages(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_scan(docs / "scan.pdf", page_count=3)
    replies = iter(
        [
            {"text": ["good"], "conf": [95]},
            {"text": ["bad"], "conf": [10]},
            RuntimeError("Tesseract process timeout"),
        ]
    )

    def read(*args: object, **options: object) -> dict[str, list]:
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return {**reply, "block_num": [1], "par_num": [1], "line_num": [1]}

    monkeypatch.setattr(pytesseract, "image_to_data", read)
    result = sync.index_file(docs, "scan.pdf")

    assert [chunk.text for chunk in result.chunks] == ["good"]
    assert result.ocr_pages == (1,)
    assert result.skipped_pages == (2, 3)
    assert result.timed_out_pages == (3,)
