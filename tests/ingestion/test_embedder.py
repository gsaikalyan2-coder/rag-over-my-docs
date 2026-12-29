"""Offline tests for the embedder. The model is always a fake."""

import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy
import pytest

from rag import config
from rag.contracts import Chunk
from rag.ingestion import embedder


class FakeModel:
    """Stands in for SentenceTransformer. One word is one token."""

    loaded: list[str] = []

    def __init__(self, name: str) -> None:
        time.sleep(0.05)  # long enough for two threads to collide
        FakeModel.loaded.append(name)
        self.encode_calls: list[tuple[list[str], int]] = []

    def encode(
        self, texts: list[str], batch_size: int, show_progress_bar: bool
    ) -> numpy.ndarray:
        self.encode_calls.append((texts, batch_size))
        return numpy.array([[len(text), 1] for text in texts], dtype="float32")

    def tokenizer(self, texts: list[str], truncation: bool, **options: bool) -> dict:
        assert truncation is False
        # The real tokenizer also adds a start and an end token.
        return {"input_ids": [["<s>", *text.split(), "</s>"] for text in texts]}


@pytest.fixture(autouse=True)
def fake_model(monkeypatch: pytest.MonkeyPatch, no_real_model: None) -> None:
    monkeypatch.setattr(FakeModel, "loaded", [])
    library = SimpleNamespace(SentenceTransformer=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)


def make_chunk(words: int, lang: str = "en", kind: str = "text") -> Chunk:
    return Chunk("a.txt::00001", "w " * words, "a.txt", None, None, lang, kind)


# --- Loading -----------------------------------------------------------------
def test_importing_the_module_does_not_load_torch() -> None:
    code = (
        "import sys, rag.ingestion.embedder, rag.ingestion.tokenizer; "
        "sys.exit('torch' in sys.modules or 'sentence_transformers' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=config.PROJECT_ROOT)
    assert result.returncode == 0


def test_model_is_loaded_once_and_only_when_needed() -> None:
    assert embedder.embed_texts([], "passage: ") == []
    assert embedder.count_tokens([]) == []
    assert not embedder.count_cut_off_chunks([])
    assert FakeModel.loaded == []

    embedder.embed_texts(["one"], "passage: ")
    embedder.embed_texts(["two"], "query: ")
    embedder.count_tokens(["three"])
    assert FakeModel.loaded == [config.EMBEDDING_MODEL]


def test_two_threads_load_the_model_only_once() -> None:
    threads = [threading.Thread(target=embedder.get_model) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(FakeModel.loaded) == 1


# --- Embedding ---------------------------------------------------------------
@pytest.mark.parametrize(
    "prefix", [config.EMBEDDING_PASSAGE_PREFIX, config.EMBEDDING_QUERY_PREFIX]
)
def test_texts_get_the_prefix_and_become_plain_lists(prefix: str) -> None:
    vectors = embedder.embed_texts(["tea", "பூங்கா"], prefix)
    assert vectors == [[len(prefix) + 3, 1], [len(prefix) + 6, 1]]
    assert type(vectors[0]) is list and type(vectors[0][0]) is float
    assert embedder.get_model().encode_calls == [
        ([f"{prefix}tea", f"{prefix}பூங்கா"], config.EMBEDDING_BATCH_SIZE)
    ]


# --- Tokens ------------------------------------------------------------------
def test_token_count_includes_the_prefix_and_the_added_tokens() -> None:
    # <s> passage: one two </s>
    assert embedder.count_tokens(["one two", ""]) == [5, 3]


def test_cut_off_chunks_are_counted_by_language_and_kind() -> None:
    longest_allowed = config.EMBEDDING_MAX_TOKENS - 3  # prefix, start and end
    chunks = [
        make_chunk(longest_allowed),
        make_chunk(longest_allowed + 1),
        make_chunk(longest_allowed + 1, "ta", "table"),
        make_chunk(longest_allowed + 90, "ta", "table"),
        make_chunk(5, "hi", "ocr"),
    ]
    assert embedder.count_cut_off_chunks(chunks) == {
        ("en", "text"): 1,
        ("ta", "table"): 2,
    }
