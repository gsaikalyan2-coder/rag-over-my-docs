"""Tests for a whole ingest run. The embedding model and Tesseract are fakes."""

import io
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytesseract
import pytest

from rag import config, ingest
from rag.contracts import IngestReport
from rag.ingestion import embedder, error_log, indexer, sync
from rag.ingestion.manifest import load_manifest
from rag.ingestion.ocr import get_cache_path, hash_file
from rag.ingestion.summary import RunDetails, format_summary, format_time
from tests.ingestion.test_sync import (
    NEW,
    OLD,
    assert_index_is,
    lock,
    move,
    raise_error,
    snapshot,
    stop_at,
    write,
    write_scan,
)

SAMPLES = ("garden_notes.txt", "kettle_manual.pdf", "library_rules.docx", "train_guide.md")
TAMIL_NAME = "குறிப்பு.md"
HINDI_NAME = "नोट.md"


class FakeModel:
    """Stands in for SentenceTransformer. One word is one token."""

    loaded = 0
    error: Exception | None = None

    def __init__(self, name: str) -> None:
        if FakeModel.error:
            raise FakeModel.error
        FakeModel.loaded += 1

    def encode(self, texts: list[str], **options: object) -> numpy.ndarray:
        return numpy.array([[1, len(text), ord(text[-1])] for text in texts], dtype=float)

    def tokenizer(self, texts: list[str], **options: object) -> dict[str, list]:
        return {"input_ids": [text.split() for text in texts]}


class FakeTesseract:
    """Gives one reply for each page: a confidence, or an error to raise."""

    def __init__(self) -> None:
        self.replies: list[int | BaseException] = []  # 95 when it is empty
        self.calls = 0

    def __call__(self, *args: object, **options: object) -> dict[str, list]:
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else 95
        if isinstance(reply, BaseException):
            raise reply
        numbers = {name: [1] for name in ("block_num", "par_num", "line_num")}
        return {"text": ["scanned"], "conf": [reply], **numbers}


@pytest.fixture(autouse=True)
def model(monkeypatch: pytest.MonkeyPatch, no_real_model: None) -> type[FakeModel]:
    monkeypatch.setattr(FakeModel, "loaded", 0)
    monkeypatch.setattr(FakeModel, "error", None)
    library = SimpleNamespace(SentenceTransformer=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)
    return FakeModel


@pytest.fixture(autouse=True)
def tesseract(monkeypatch: pytest.MonkeyPatch, no_real_tesseract: None) -> FakeTesseract:
    fake = FakeTesseract()
    monkeypatch.setattr(config, "find_tesseract", lambda: "tesseract.exe")
    monkeypatch.setattr(pytesseract, "get_languages", lambda: ["eng", "tam", "hin"])
    monkeypatch.setattr(pytesseract, "image_to_data", fake)
    return fake


@pytest.fixture
def docs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return an empty docs folder that main() uses."""
    folder = tmp_path / "docs"
    folder.mkdir()
    monkeypatch.setattr(config, "DOCS_DIR", folder)
    return folder


def read_log() -> str:
    """Return the error log, or "" when there is none."""
    path = config.INGEST_ERRORS_PATH
    return path.read_text(encoding="utf-8") if path.exists() else ""


def lose_chroma(monkeypatch: pytest.MonkeyPatch) -> None:
    """Act as if data/chroma/ was deleted. Windows cannot delete it while open."""
    monkeypatch.setattr(config, "CHROMA_DIR", config.DATA_DIR / "new_chroma")


# --- Normal runs -------------------------------------------------------------
def test_sample_documents_then_a_run_without_work(
    docs: Path,
    model: type[FakeModel],
    tesseract: FakeTesseract,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in (*SAMPLES, "scanned_notice.pdf"):
        shutil.copy(config.SAMPLE_DOCS_DIR / name, docs)

    report = ingest.ingest_documents(docs)

    names = tuple(sorted((*SAMPLES, "scanned_notice.pdf")))
    assert report == IngestReport(added=names, changed=(), removed=(), failed=())
    assert_index_is(docs, *names)
    output = capsys.readouterr().out
    assert "[1/5] garden_notes.txt" in output
    assert "OCR: page 3 of 3" in output
    assert "Chunks over 512 tokens" in output
    assert "Problems are listed" not in output
    assert read_log() == ""

    # A second program start, where nothing may load the model.
    embedder.load_model.cache_clear()
    monkeypatch.setattr(model, "error", RuntimeError("must not be loaded"))
    calls = tesseract.calls
    assert ingest.ingest_documents(docs) == IngestReport((), (), (), ())
    output = capsys.readouterr().out
    assert "Unchanged: 5" in output
    assert "Chunks over" not in output and "Loading" not in output
    assert (model.loaded, tesseract.calls) == (1, calls)


def test_every_kind_of_change_in_one_run(
    docs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for path in ("same.md", "edit.md", "old/move.md", "delete.md", "a/twice.md"):
        write(docs, path, OLD)
    ingest.ingest_documents(docs)
    write(docs, "new.md", NEW)
    write(docs, "edit.md", NEW)
    move(docs, "old/move.md", "other/move.md")
    (docs / "delete.md").unlink()
    write(docs, "b/twice.md", NEW)
    capsys.readouterr()

    report = ingest.ingest_documents(docs)

    assert report == IngestReport(
        added=("new.md",),
        changed=("edit.md",),
        removed=("delete.md",),
        failed=("twice.md",),
    )
    assert_index_is(docs, "same.md", "edit.md", "other/move.md", "new.md", "a/twice.md")
    output = capsys.readouterr().out
    assert "- other/move.md" in output
    assert (
        "- b/twice.md: has the same name as a/twice.md. "
        "Rename one of them to index both"
    ) in output
    assert "Problems are listed in" in output
    assert "using a/twice.md, skipping b/twice.md" in read_log()


def test_run_that_only_deletes_does_not_load_the_model(
    docs: Path, model: type[FakeModel]
) -> None:
    write(docs, "a.md", OLD)
    write(docs, "b.md", OLD)
    ingest.ingest_documents(docs)
    embedder.load_model.cache_clear()
    (docs / "b.md").unlink()

    assert ingest.ingest_documents(docs).removed == ("b.md",)
    assert model.loaded == 1
    assert_index_is(docs, "a.md")


def test_nothing_to_index(docs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert ingest.main() == 0
    assert "There is nothing to index" in capsys.readouterr().out


# --- Files that fail ---------------------------------------------------------
def test_bad_files_do_not_stop_the_good_ones(
    docs: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    write(docs, "a.md", OLD)
    (docs / "b.pdf").write_bytes(b"this is not a PDF")
    (docs / "c.txt").write_bytes(b"\xff\xfe\xff")
    (docs / "d.docx").write_bytes(b"this is not a Word file")
    write(docs, "locked.md", OLD)
    write(docs, "z.md", OLD)
    lock(monkeypatch, "locked.md")

    assert ingest.main() == 0

    assert_index_is(docs, "a.md", "z.md")
    output = capfd.readouterr()
    assert "Failed:    4" in output.out
    assert "- b.pdf: The file is damaged or not a real PDF" in output.out
    assert "- d.docx: The file is damaged or not a real Word file" in output.out
    assert "- c.txt: Not a UTF-8 text file" in output.out
    assert "- locked.md: cannot be opened" in output.out
    assert "Traceback" not in output.out + output.err + read_log()
    assert "MuPDF" not in output.out + output.err
    for name in ("b.pdf", "c.txt", "d.docx", "locked.md"):
        assert name in read_log()


# --- Problems at the start ---------------------------------------------------
def break_tesseract(monkeypatch: pytest.MonkeyPatch, docs: Path) -> None:
    monkeypatch.setattr(config, "find_tesseract", lambda: None)


def break_language(monkeypatch: pytest.MonkeyPatch, docs: Path) -> None:
    monkeypatch.setattr(pytesseract, "get_languages", lambda: ["eng", "hin"])


def break_docs(monkeypatch: pytest.MonkeyPatch, docs: Path) -> None:
    monkeypatch.setattr(config, "DOCS_DIR", docs / "missing")


def break_model(monkeypatch: pytest.MonkeyPatch, docs: Path) -> None:
    embedder.load_model.cache_clear()
    monkeypatch.setattr(FakeModel, "error", OSError("no internet"))


@pytest.mark.parametrize(
    ("break_something", "message"),
    [
        (break_tesseract, "Tesseract is not installed"),
        (break_language, "languages are missing: tam"),
        (break_docs, "docs folder does not exist"),
        (break_model, "cannot be loaded: no internet"),
    ],
)
def test_problem_at_the_start_changes_nothing(
    break_something: Callable[[pytest.MonkeyPatch, Path], None],
    message: str,
    docs: Path,
    tesseract: FakeTesseract,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write(docs, "a.md", OLD)
    write(docs, "gone.md", OLD)
    assert ingest.main() == 0
    before = snapshot()
    (docs / "gone.md").unlink()
    write(docs, "a.md", NEW)
    write_scan(docs / "scan.pdf")
    break_something(monkeypatch, docs)
    capsys.readouterr()

    assert ingest.main() == 1

    assert snapshot() == before
    assert tesseract.calls == 0
    output = capsys.readouterr()
    assert message in output.out and message in read_log()
    assert "Traceback" not in output.out + output.err


# --- Stopping halfway --------------------------------------------------------
def prepare_three_changed_files(docs: Path) -> None:
    """Index three files, then change all of them. The second one is a scan."""
    write(docs, "a.md", OLD)
    write_scan(docs / "b.pdf", page_count=1)
    write(docs, "c.md", OLD)
    assert ingest.main() == 0
    write(docs, "a.md", NEW)
    write_scan(docs / "b.pdf", page_count=3)
    write(docs, "c.md", NEW)


def assert_next_run_repairs(docs: Path) -> None:
    """Check that one more run leaves a complete index."""
    assert ingest.main() == 0
    assert_index_is(docs, "a.md", "b.pdf", "c.md")


def read_texts(source: str) -> list[str]:
    """Return the stored texts of one file."""
    return [chunk.text for chunk in indexer.read_all_chunks() if chunk.source == source]


def test_tesseract_disappears_halfway(
    docs: Path, tesseract: FakeTesseract, capsys: pytest.CaptureFixture[str]
) -> None:
    prepare_three_changed_files(docs)
    old_scan, old_last = read_texts("b.pdf"), read_texts("c.md")
    tesseract.replies = [95, pytesseract.TesseractNotFoundError()]

    assert ingest.main() == 1

    assert "Tesseract does not start any more" in capsys.readouterr().out
    assert len(read_texts("a.md")) == 4  # finished before the problem
    assert read_texts("b.pdf") == old_scan
    assert read_texts("c.md") == old_last
    assert_next_run_repairs(docs)


@pytest.mark.parametrize("step", ["save_entry", "remove_file", "add_chunks"])
def test_storing_fails_halfway(
    step: str,
    docs: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prepare_three_changed_files(docs)
    old_last = read_texts("c.md")
    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(sync, step, raise_error(OSError("No space left on device")))
        assert ingest.main() == 1

    output = capsys.readouterr().out
    assert "Cannot update the index (a.md): No space left on device" in output
    assert "[2/3]" not in output  # it stopped at the first file
    assert read_texts("c.md") == old_last
    assert_next_run_repairs(docs)


def use_other_vector_size(
    model: type[FakeModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Act as if the embedding model was changed: 2 numbers per vector, not 3."""
    monkeypatch.setattr(
        model, "encode", lambda self, texts, **_: numpy.ones((len(texts), 2))
    )


def test_vectors_of_another_size_change_nothing(
    docs: Path,
    model: type[FakeModel],
    tesseract: FakeTesseract,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_scan(docs / "scan.pdf")
    for name in ("deleted.md", "moved.md", "changed.md"):
        write(docs, name, OLD)
    assert ingest.main() == 0
    (docs / "deleted.md").unlink()
    move(docs, "moved.md", "other/moved.md")
    write(docs, "changed.md", NEW)
    write_scan(docs / "new_scan.pdf", page_count=3)
    before = snapshot()
    tesseract.calls = 0
    capsys.readouterr()
    use_other_vector_size(model, monkeypatch)

    for _ in range(2):  # running again does not change anything either
        assert ingest.main() == 1
        output = capsys.readouterr().out
        assert "The embedding model has changed" in output
        assert "Delete the folder data/chroma/" in output
        assert "[1/" not in output  # it stopped before the first file
        assert snapshot() == before
        assert tesseract.calls == 0
    assert "The embedding model has changed" in read_log()

    lose_chroma(monkeypatch)
    assert ingest.main() == 0
    assert_index_is(docs, "scan.pdf", "other/moved.md", "changed.md", "new_scan.pdf")
    assert tesseract.calls == 3  # only the new scan, the saved OCR was kept


def test_refused_vectors_without_old_chunks_explain_the_way_out(
    docs: Path,
    model: type[FakeModel],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write(docs, "a.md", OLD)
    assert ingest.main() == 0
    indexer.remove_file("a.md")  # ChromaDB is empty but remembers the vector size
    use_other_vector_size(model, monkeypatch)

    assert ingest.main() == 1
    assert "If it happens again, delete the folder data/chroma/" in capsys.readouterr().out

    lose_chroma(monkeypatch)
    assert ingest.main() == 0
    assert_index_is(docs, "a.md")


def test_ctrl_c_during_ocr(
    docs: Path, tesseract: FakeTesseract, capfd: pytest.CaptureFixture[str]
) -> None:
    write(docs, "a.md", OLD)
    write_scan(docs / "b.pdf", page_count=3)
    write(docs, "c.md", OLD)
    tesseract.replies = [95, KeyboardInterrupt()]

    assert ingest.main() == 130

    output = capfd.readouterr()
    assert "Files finished in this run: 1." in output.out
    assert "Finished OCR pages are saved" in output.out
    assert "Run the same command again" in output.out
    assert "Traceback" not in output.out + output.err

    tesseract.calls = 0
    assert_next_run_repairs(docs)
    output = capfd.readouterr().out
    assert tesseract.calls == 2
    assert "page 1 of 3" not in output  # a saved page is not shown as new work
    assert "page 2 of 3" in output and "page 3 of 3" in output


# --- ChromaDB is gone --------------------------------------------------------
@pytest.mark.parametrize("is_stopped", [False, True])
def test_lost_chroma_is_built_again_without_ocr(
    is_stopped: bool,
    docs: Path,
    tesseract: FakeTesseract,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write(docs, "a.md", OLD)
    write_scan(docs / "b.pdf")
    write(docs, "c.md", OLD)
    assert ingest.main() == 0
    tesseract.calls = 0
    lose_chroma(monkeypatch)
    capsys.readouterr()

    if is_stopped:
        index_file = ingest.index_file

        def stop_at_second_file(docs_dir: Path, path: str, *rest: object) -> object:
            if path == "b.pdf":
                raise KeyboardInterrupt
            return index_file(docs_dir, path, *rest)

        with monkeypatch.context() as patch:
            patch.setattr(ingest, "index_file", stop_at_second_file)
            assert ingest.main() == 130
        assert indexer.list_sources() == {"a.md"}
    assert ingest.main() == 0

    assert_index_is(docs, "a.md", "b.pdf", "c.md")
    assert tesseract.calls == 0
    assert "Every file is indexed again" in capsys.readouterr().out
    assert "ChromaDB has no chunks" in read_log()


def test_first_run_stopped_early_is_not_called_lost(
    docs: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write(docs, "a.md", OLD)
    with monkeypatch.context() as patch:
        stop_at("after removing", patch)
        assert ingest.main() == 130
    assert ingest.main() == 0
    assert "are gone" not in capsys.readouterr().out
    assert_index_is(docs, "a.md")


# --- Summary and log ---------------------------------------------------------
def test_summary_shows_pages_empty_files_and_cut_off_chunks(
    docs: Path, tesseract: FakeTesseract, capsys: pytest.CaptureFixture[str]
) -> None:
    timeout = RuntimeError("Tesseract process timeout")
    tesseract.replies = [10, timeout, 20, 95]
    write_scan(docs / "scan.pdf", page_count=4)
    write(docs, "empty.txt", "")
    write(docs, "long.md", "a " * 740)  # 741 tokens with the prefix

    assert ingest.main() == 0

    output = capsys.readouterr().out
    assert "Skipped OCR pages (unclear or failed): 2\n    - scan.pdf: page 1, 3" in output
    assert "Timed-out OCR pages: 1\n    - scan.pdf: page 2" in output
    assert "Files without searchable text: 1\n    - empty.txt" in output
    assert "(the end is cut off): 1\n    - en, text: 1" in output
    log = read_log()
    assert "scan.pdf, page 1: OCR score 10.0 is below 75" in log
    assert "scan.pdf, page 2: OCR took too long" in log
    assert "scanned" not in log  # no document text

    assert ingest.main() == 0  # still shown in a run without work
    assert "- empty.txt" in capsys.readouterr().out


def test_log_is_kept_and_has_a_date(docs: Path) -> None:
    (docs / TAMIL_NAME).write_bytes(b"\xff")
    ingest.main()
    first = read_log()
    ingest.main()
    assert read_log().startswith(first)
    assert read_log().count(TAMIL_NAME) == 4  # path and reason, in two runs
    assert first[:2] == "20" and first[4] == "-"


def test_log_that_cannot_be_written_does_not_stop_the_run(
    docs: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    config.INGEST_ERRORS_PATH.mkdir()  # a folder in its place
    write(docs, "a.md", OLD)
    (docs / "b.txt").write_bytes(b"\xff")
    (docs / "c.txt").write_bytes(b"\xff")

    assert ingest.main() == 0

    output = capfd.readouterr()
    assert output.out.count("error log cannot be written") == 1
    assert "Traceback" not in output.err
    assert_index_is(docs, "a.md")


class BrokenStream:
    """Stands in for the open log file. The named method fails, like on a full disk."""

    def __init__(self, broken: str) -> None:
        setattr(self, broken, raise_error(OSError("No space left on device")))

    def write(self, text: str) -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.mark.parametrize("broken", ["flush", "close"])
@pytest.mark.parametrize(
    "error, exit_code, message",
    [
        (None, 0, "This run"),
        (KeyboardInterrupt(), 130, "Stopped with Ctrl+C"),
        (sync.StorageError("Cannot update the index"), 1, "Stopped. Cannot update"),
    ],
)
def test_log_that_fails_while_closing_hides_nothing(
    broken: str,
    error: BaseException | None,
    exit_code: int,
    message: str,
    docs: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    (docs / "a.txt").write_bytes(b"\xff")  # makes the run write to the log
    (docs / "b.txt").write_bytes(b"\xff")
    monkeypatch.setattr(error_log.ErrorLog, "_open", lambda self: BrokenStream(broken))
    if error:
        monkeypatch.setattr(ingest, "clean_ocr_cache", raise_error(error))

    assert ingest.main() == exit_code

    output = capfd.readouterr()
    assert message in output.out
    assert output.out.count("error log cannot be written") == 1
    assert "Traceback" not in output.out + output.err


def test_log_only_collects_during_a_run() -> None:
    with error_log.open_error_log():
        ingest.logger.warning("inside")
    ingest.logger.warning("outside")
    assert "inside" in read_log() and "outside" not in read_log()


def test_indian_file_names_on_an_old_windows_screen(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(docs, TAMIL_NAME, OLD)
    write(docs, HINDI_NAME, OLD)
    write(docs, f"copy/{TAMIL_NAME}", NEW)
    (docs / "உடைந்த.pdf").write_bytes(b"broken")
    screen = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(screen, encoding="cp1252"))

    exit_code = ingest.main()
    output = screen.getvalue().decode("cp1252")

    assert exit_code == 0
    assert indexer.list_sources() == {TAMIL_NAME, HINDI_NAME}
    assert r"\u0b95" in output  # letters it cannot show are written as codes
    assert "உடைந்த.pdf" in read_log()


def test_saved_ocr_of_a_deleted_file_is_removed(docs: Path) -> None:
    write(docs, "a.md", OLD)
    write_scan(docs / "scan.pdf")
    saved = get_cache_path(hash_file(docs / "scan.pdf"))
    ingest.main()
    assert saved.exists()
    (docs / "scan.pdf").unlink()
    ingest.main()
    assert not saved.exists()
    assert set(load_manifest()) == {"a.md"}


@pytest.mark.parametrize(
    ("seconds", "text"), [(3.4, "3 s"), (65, "1 min 5 s"), (3909, "1 h 5 min 9 s")]
)
def test_time(seconds: float, text: str) -> None:
    assert format_time(seconds) == text


def test_cut_off_chunks_by_language_and_kind() -> None:
    def details(counts: Sequence | None) -> RunDetails:
        cut_off = None if counts is None else Counter(dict(counts))
        return RunDetails(("a",), (), (), (), (), {}, {}, {}, (), cut_off)

    counts = [(("ta", "table"), 2), (("en", "text"), 1)]
    text = format_summary(details(counts), Path("docs"), 1, None)
    assert "cut off): 3\n    - en, text: 1\n    - ta, table: 2" in text
    assert "cut off" not in format_summary(details(None), Path("docs"), 1, None)
