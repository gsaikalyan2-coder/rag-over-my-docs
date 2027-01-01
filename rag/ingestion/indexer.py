"""Store chunks in the two search indexes.

ChromaDB holds the chunks and their vectors, and is the source of truth. BM25
(keyword search) is always built from the chunks stored in ChromaDB.
"""

import hashlib
import json
import logging
import os
import pickle
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import chromadb
from chromadb.api import ClientAPI
from rank_bm25 import BM25Okapi

from rag import config
from rag.contracts import Chunk
from rag.ingestion.tokenizer import tokenize_for_bm25

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Bm25Index:
    """The keyword index, as saved in BM25_PATH."""

    chunk_ids: tuple[str, ...]  # same order as the scores of `bm25`
    fingerprint: str  # of the chunks it was built from
    bm25: BM25Okapi | None  # None when there are no words to search


# --- ChromaDB ----------------------------------------------------------------
def get_client() -> ClientAPI:
    """Open the database in CHROMA_DIR, with usage reporting turned off.

    ChromaDB reuses an open database, so calling this often is cheap.
    """
    return chromadb.PersistentClient(
        path=config.CHROMA_DIR,
        settings=chromadb.Settings(anonymized_telemetry=False),
    )


def get_collection() -> chromadb.Collection:
    """Return the collection that holds all chunks. Creates it when missing."""
    return get_client().get_or_create_collection(
        config.CHROMA_COLLECTION,
        configuration={"hnsw": {"space": config.CHROMA_DISTANCE}},
        embedding_function=None,  # we make the vectors ourselves
    )


def add_chunks(chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None:
    """Store chunks with their vectors, which must be in the same order.

    Remove the old chunks of the file first: ChromaDB ignores a chunk whose ID
    is already stored.
    """
    collection = get_collection()
    batch_size = get_client().get_max_batch_size()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            embeddings=vectors[start : start + batch_size],
            documents=[chunk.text for chunk in batch],
            metadatas=[make_metadata(chunk) for chunk in batch],
        )


def remove_file(source: str) -> None:
    """Remove all chunks of one file. Does nothing when there are none."""
    get_collection().delete(where={"source": source})


def has_chunks() -> bool:
    """Tell whether ChromaDB holds any chunk. Does not create a database."""
    return config.CHROMA_DIR.exists() and get_collection().count() > 0


def get_stored_vector_size() -> int | None:
    """Return how many numbers a stored vector has, or None without any chunk."""
    if not has_chunks():
        return None
    stored = get_collection().get(limit=1, include=["embeddings"])
    return len(stored["embeddings"][0])


def list_sources() -> set[str]:
    """Return the file names that have chunks in ChromaDB."""
    stored = get_collection().get(include=["metadatas"])
    return {metadata["source"] for metadata in stored["metadatas"]}


def read_all_chunks() -> list[Chunk]:
    """Return every stored chunk, sorted by chunk ID."""
    stored = get_collection().get(include=["documents", "metadatas"])
    chunks = [
        make_chunk(chunk_id, text, metadata)
        for chunk_id, text, metadata in zip(
            stored["ids"], stored["documents"], stored["metadatas"]
        )
    ]
    return sorted(chunks, key=lambda chunk: chunk.chunk_id)


def make_metadata(chunk: Chunk) -> dict[str, str | int]:
    """Return the chunk's fields for ChromaDB, which cannot store None.

    A field that is None is left out. The ID and the text are stored separately.
    """
    return {
        name: value
        for name, value in asdict(chunk).items()
        if name not in ("chunk_id", "text") and value is not None
    }


def make_chunk(chunk_id: str, text: str, metadata: dict[str, str | int]) -> Chunk:
    """Rebuild a chunk from ChromaDB. A field that was left out becomes None."""
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        source=metadata["source"],
        page=metadata.get("page"),
        section=metadata.get("section"),
        lang=metadata["lang"],
        kind=metadata["kind"],
    )


# --- BM25 --------------------------------------------------------------------
def rebuild_bm25() -> None:
    """Build BM25 from all chunks in ChromaDB and save it in BM25_PATH.

    It is written to a temporary file first, so BM25_PATH is never half written.
    """
    chunks = read_all_chunks()
    words = [tokenize_for_bm25(chunk.text) for chunk in chunks]
    index = Bm25Index(
        chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
        fingerprint=make_fingerprint(chunks),
        bm25=BM25Okapi(words) if any(words) else None,  # it crashes without words
    )
    config.BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = config.BM25_PATH.with_suffix(".tmp")
    temporary_path.write_bytes(pickle.dumps(index))
    os.replace(temporary_path, config.BM25_PATH)


def load_bm25() -> Bm25Index | None:
    """Return the saved BM25 index, or None when it is missing or damaged."""
    if not config.BM25_PATH.exists():
        return None
    try:
        index = pickle.loads(config.BM25_PATH.read_bytes())
    except Exception:  # a damaged pickle file can raise almost any error
        logger.warning("The BM25 file is damaged: %s", config.BM25_PATH.name)
        return None
    return index if isinstance(index, Bm25Index) else None


def bm25_matches_chroma() -> bool:
    """Tell whether BM25 was built from exactly the chunks now in ChromaDB."""
    index = load_bm25()
    return index is not None and index.fingerprint == make_fingerprint(read_all_chunks())


def sync_bm25() -> bool:
    """Rebuild BM25 when it does not match ChromaDB. Tell whether it was rebuilt.

    The stored chunks are used, so no file is read, scanned or embedded again.
    """
    if bm25_matches_chroma():
        return False
    logger.info("BM25 does not match ChromaDB and is rebuilt")
    rebuild_bm25()
    return True


def make_fingerprint(chunks: Sequence[Chunk]) -> str:
    """Return a value that changes when any chunk ID or chunk text changes.

    INGEST_LOGIC_VERSION is included, so BM25 is also rebuilt after a change in
    how text is split into words.
    """
    content = [
        config.INGEST_LOGIC_VERSION,
        [(chunk.chunk_id, chunk.text) for chunk in chunks],
    ]
    return hashlib.sha256(json.dumps(content).encode()).hexdigest()
