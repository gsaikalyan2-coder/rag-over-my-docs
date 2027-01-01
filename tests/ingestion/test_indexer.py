"""Tests for the ChromaDB and BM25 indexes. The vectors are made up."""

import os
import pickle
from collections.abc import Sequence
from dataclasses import replace

import pytest

from rag import config
from rag.contracts import Chunk
from rag.ingestion import indexer


def replace_file_chunks(source: str, chunks: Sequence[Chunk]) -> None:
    """Replace the chunks of one file, with a small vector made from each text."""
    vectors = [[1.0, float(len(c.text)), float(ord(c.text[0]))] for c in chunks]
    indexer.remove_file(source)
    indexer.add_chunks(chunks, vectors)


def make_chunk(number: int, text: str, source: str = "a.pdf") -> Chunk:
    """Return a chunk of a PDF page."""
    chunk_id = f"{source}::{number:05d}"
    return Chunk(chunk_id, text, source, page=number, section=None, lang="en", kind="text")


# --- ChromaDB ----------------------------------------------------------------
def test_chunks_read_back_exactly_equal() -> None:
    chunks = [
        Chunk("a.pdf::00001", "Boil water.\nThen wait.", "a.pdf", 3, None, "en", "text"),
        Chunk("b.md::00001", "வணக்கம் உலகம்", "b.md", None, "அறிமுகம்", "ta", "text"),
        Chunk("c.txt::00001", " | नमस्ते | 1 | ", "c.txt", None, None, "hi", "table"),
        Chunk("d.pdf::00001", "scan", "d.pdf", 1, None, "en", "ocr"),
    ]
    for chunk in chunks:
        replace_file_chunks(chunk.source, [chunk])

    assert indexer.read_all_chunks() == chunks


def test_collection_uses_cosine_and_the_configured_folder() -> None:
    collection = indexer.get_collection()

    assert collection.configuration["hnsw"]["space"] == "cosine"
    assert (config.CHROMA_DIR / "chroma.sqlite3").exists()
    assert indexer.get_client().get_settings().anonymized_telemetry is False


def test_replace_removes_old_chunks_of_that_file_only() -> None:
    other = make_chunk(1, "other file", source="b.pdf")
    replace_file_chunks("b.pdf", [other])
    replace_file_chunks("a.pdf", [make_chunk(n, f"old {n}") for n in (1, 2, 3)])
    new = replace(make_chunk(1, "new"), page=None, section="Heading")

    replace_file_chunks("a.pdf", [new])

    assert indexer.read_all_chunks() == [new, other]


def test_replace_with_no_chunks_leaves_nothing_of_the_file() -> None:
    replace_file_chunks("a.pdf", [make_chunk(1, "old")])
    replace_file_chunks("a.pdf", [])
    assert indexer.read_all_chunks() == []


def test_remove_file() -> None:
    kept = make_chunk(1, "kept", source="b.pdf")
    replace_file_chunks("a.pdf", [make_chunk(1, "gone")])
    replace_file_chunks("b.pdf", [kept])

    indexer.remove_file("a.pdf")
    indexer.remove_file("never_indexed.pdf")

    assert indexer.read_all_chunks() == [kept]


def test_more_chunks_than_one_batch_allows() -> None:
    # The real limit, so this fails if ChromaDB refuses the batches.
    count = indexer.get_client().get_max_batch_size() + 1
    chunks = [make_chunk(n, f"text {n}") for n in range(1, count + 1)]

    replace_file_chunks("a.pdf", chunks)

    assert indexer.read_all_chunks() == chunks


# --- BM25 --------------------------------------------------------------------
def test_bm25_keeps_chunk_ids_in_the_order_of_its_scores() -> None:
    replace_file_chunks("b.pdf", [make_chunk(1, "red apple", source="b.pdf")])
    texts = ["green pear", "blue plum", "Yellow LEMON"]
    chunks = [make_chunk(n, text) for n, text in enumerate(texts, start=1)]
    replace_file_chunks("a.pdf", chunks)

    indexer.rebuild_bm25()

    index = indexer.load_bm25()
    assert index.chunk_ids == tuple(c.chunk_id for c in indexer.read_all_chunks())
    scores = index.bm25.get_scores(["lemon"])
    assert index.chunk_ids[scores.argmax()] == "a.pdf::00003"


def test_bm25_match_follows_every_change() -> None:
    assert not indexer.bm25_matches_chroma()  # no file yet

    replace_file_chunks("a.pdf", [make_chunk(1, "ten litres")])
    indexer.rebuild_bm25()
    assert indexer.bm25_matches_chroma()

    replace_file_chunks("a.pdf", [make_chunk(1, "two litres")])  # same ID
    assert not indexer.bm25_matches_chroma()
    indexer.rebuild_bm25()
    assert indexer.bm25_matches_chroma()

    indexer.remove_file("a.pdf")
    assert not indexer.bm25_matches_chroma()


def test_bm25_does_not_match_after_the_ingest_logic_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indexer.rebuild_bm25()
    monkeypatch.setattr(config, "INGEST_LOGIC_VERSION", config.INGEST_LOGIC_VERSION + 1)
    assert not indexer.bm25_matches_chroma()


@pytest.mark.parametrize("damage", ["cut", "empty", "text", "other object"])
def test_damaged_bm25_file_does_not_match(damage: str) -> None:
    replace_file_chunks("a.pdf", [make_chunk(1, "apple")])
    indexer.rebuild_bm25()
    content = config.BM25_PATH.read_bytes()
    damaged = {
        "cut": content[: len(content) // 2],
        "empty": b"",
        "text": b"not a pickle",
        "other object": pickle.dumps(["a.pdf::00001"]),
    }
    config.BM25_PATH.write_bytes(damaged[damage])

    assert indexer.load_bm25() is None
    assert not indexer.bm25_matches_chroma()


def test_stopping_before_the_swap_keeps_the_old_bm25_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replace_file_chunks("a.pdf", [make_chunk(1, "apple")])
    indexer.rebuild_bm25()
    before = config.BM25_PATH.read_bytes()
    replace_file_chunks("a.pdf", [make_chunk(1, "pear")])

    def stop(*paths: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        indexer.rebuild_bm25()

    assert config.BM25_PATH.read_bytes() == before
    assert not indexer.bm25_matches_chroma()


def test_sync_rebuilds_bm25_only_when_it_does_not_match() -> None:
    replace_file_chunks("a.pdf", [make_chunk(1, "apple")])

    assert indexer.sync_bm25() is True
    assert indexer.bm25_matches_chroma()
    assert indexer.sync_bm25() is False


def test_has_chunks_and_list_sources() -> None:
    assert not indexer.has_chunks()
    assert not config.CHROMA_DIR.exists()  # only looking creates nothing

    replace_file_chunks("a.pdf", [make_chunk(1, "one"), make_chunk(2, "two")])
    replace_file_chunks("b.pdf", [make_chunk(1, "three", source="b.pdf")])

    assert indexer.has_chunks()
    assert indexer.list_sources() == {"a.pdf", "b.pdf"}


def test_vector_size_of_the_stored_chunks() -> None:
    assert indexer.get_stored_vector_size() is None
    assert not config.CHROMA_DIR.exists()  # asking does not create a database

    replace_file_chunks("a.pdf", [make_chunk(1, "text")])
    assert indexer.get_stored_vector_size() == 3

    indexer.remove_file("a.pdf")
    assert indexer.get_stored_vector_size() is None


def test_empty_index_works() -> None:
    assert indexer.read_all_chunks() == []
    indexer.rebuild_bm25()
    assert indexer.load_bm25().chunk_ids == ()
    assert indexer.bm25_matches_chroma()


def test_chunks_without_any_words_do_not_crash_bm25() -> None:
    replace_file_chunks("a.pdf", [make_chunk(1, "--- !!!")])
    indexer.rebuild_bm25()
    assert indexer.load_bm25().bm25 is None
    assert indexer.bm25_matches_chroma()
