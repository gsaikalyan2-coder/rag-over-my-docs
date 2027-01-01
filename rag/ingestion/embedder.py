"""Turn texts into vectors with the local embedding model.

The model is loaded once, when it is first needed. Importing this module is
fast, because it does not load torch.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from rag import config
from rag.contracts import Chunk, ChunkKind, Language

if TYPE_CHECKING:  # only for type hints, never imported when the program runs
    from sentence_transformers import SentenceTransformer

MODEL_LOCK = threading.Lock()


def embed_texts(texts: Sequence[str], prefix: str) -> list[list[float]]:
    """Return one vector for each text.

    `prefix` is EMBEDDING_PASSAGE_PREFIX for chunks or EMBEDDING_QUERY_PREFIX
    for questions. The model ignores text after EMBEDDING_MAX_TOKENS tokens.
    """
    if not texts:
        return []
    vectors = get_model().encode(
        [prefix + text for text in texts],
        batch_size=config.EMBEDDING_BATCH_SIZE,
        show_progress_bar=False,
    )
    return vectors.tolist()


def count_tokens(texts: Sequence[str]) -> list[int]:
    """Return how many tokens the model needs for each text as a chunk.

    This includes the "passage: " prefix and the model's start and end tokens.
    """
    if not texts:
        return []
    encoded = get_model().tokenizer(
        [config.EMBEDDING_PASSAGE_PREFIX + text for text in texts],
        truncation=False,  # count everything, also what the model would ignore
        padding=False,
        verbose=False,
    )
    return [len(token_ids) for token_ids in encoded["input_ids"]]


def count_cut_off_chunks(
    chunks: Iterable[Chunk],
) -> Counter[tuple[Language, ChunkKind]]:
    """Count the chunks that are too long for the model, by language and kind.

    The model ignores the end of such a chunk. BM25 still searches all of it.
    """
    chunks = list(chunks)
    token_counts = count_tokens([chunk.text for chunk in chunks])
    return Counter(
        (chunk.lang, chunk.kind)
        for chunk, tokens in zip(chunks, token_counts)
        if tokens > config.EMBEDDING_MAX_TOKENS
    )


def get_model() -> SentenceTransformer:
    """Return the embedding model. Only the first call loads it."""
    with MODEL_LOCK:  # Streamlit runs in threads; two must not both load it
        return load_model()


@lru_cache(maxsize=1)
def load_model() -> SentenceTransformer:
    """Load the model. Use get_model() instead of calling this directly."""
    from sentence_transformers import SentenceTransformer  # slow: loads torch

    return SentenceTransformer(config.EMBEDDING_MODEL)
